"""Committed RI #3 results are consistent and carry no FinanceBench values or text."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Iterable, Iterator, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from aieng.advanced_rag.corpora.financebench import FINANCEBENCH_OPEN_SOURCE
from aieng.advanced_rag.corpora.sources import cache_dir


RI = Path(__file__).resolve().parents[1]
OUTPUTS = RI / "outputs"
STRATEGIES = ("plain", "table_aware")


@pytest.fixture(scope="module")
def scores() -> dict:
    return json.loads((OUTPUTS / "table_retrieval_scores.json").read_text())


@pytest.fixture(scope="module")
def summary() -> dict:
    return json.loads((OUTPUTS / "ingestion_summary.json").read_text())


def test_the_summary_totals_are_the_sum_of_its_documents(summary):
    documents = summary["per_document"]
    assert summary["documents"] == len(documents) == 84
    for field in ("pages", "tables", "failures"):
        assert summary[field] == sum(d[field] for d in documents.values())
    assert summary["failures"] == 0


def test_both_chunkings_score_every_question_over_every_filing(scores, summary):
    for strategy in STRATEGIES:
        row = scores[strategy]
        assert row["filings"] == summary["documents"]
        assert row["queries_scored"] == 150
        assert row["uncovered"] == []


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_every_rate_is_a_rate(scores, strategy):
    row = scores[strategy]
    for arm in row["retrieval"].values():
        assert arm["queries"] == 150
        for name in ("retrieval_failure_rate", "hit_rate", "mrr"):
            assert 0.0 <= arm[name] <= 1.0
        assert arm["retrieval_failure_rate"] + arm["hit_rate"] == pytest.approx(1.0)
    attached = row["attachment"]
    assert attached["attached_pairs"] <= attached["chunk_cell_pairs"]
    assert attached["cells_ever_complete"] <= attached["scored_cells"]


def test_table_aware_chunking_attaches_more_cells_than_plain_windows(scores):
    plain, aware = (scores[s]["attachment"] for s in STRATEGIES)
    assert aware["attachment_rate"] > plain["attachment_rate"]
    assert aware["cell_recoverable_rate"] > plain["cell_recoverable_rate"]


def test_no_result_file_carries_question_or_filing_text():
    for path in OUTPUTS.glob("*.json"):
        text = path.read_text()
        assert "evidence_text" not in text and "question" not in text, path.name


@pytest.fixture(scope="module")
def paired() -> dict:
    return json.loads((OUTPUTS / "paired_retrieval.json").read_text())


@pytest.fixture(scope="module")
def answers() -> dict:
    return json.loads((OUTPUTS / "numeric_answers.json").read_text())


def test_the_paired_run_reproduces_the_committed_rates(paired, scores):
    for arm in ("bm25", "dense"):
        at_k = paired["arms"][arm]["at_k"]
        for strategy in STRATEGIES:
            committed = scores[strategy]["retrieval"][arm]
            assert at_k[f"{strategy}_failure"] == pytest.approx(committed["retrieval_failure_rate"], abs=1e-4)
            assert at_k[f"{strategy}_mrr"] == pytest.approx(committed["mrr"], abs=1e-4)


def test_the_discordant_counts_explain_the_failure_difference(paired):
    assert paired["queries"] == 150
    for arm in paired["arms"].values():
        for view in ("at_k", "equal_budget"):
            row = arm[view]
            gap = (row["only_plain_hits"] - row["only_table_aware_hits"]) / paired["queries"]
            assert row["table_aware_failure"] - row["plain_failure"] == pytest.approx(gap, abs=1e-3)
            ci = row["failure_difference"]
            assert ci["low"] <= ci["difference"] <= ci["high"]


def test_every_numeric_arm_scores_the_same_questions(answers):
    assert answers["numeric_queries"] == 52
    for summary in answers["models"].values():
        assert len(summary["per_query"]) == answers["numeric_queries"]
        for arm, row in summary["arms"].items():
            assert sum(summary["verdicts"][arm].values()) == answers["numeric_queries"]
            assert row["correct"] == summary["verdicts"][arm].get("correct", 0)
        for arm, stages in summary["stages"].items():
            assert sum(stages.values()) == answers["numeric_queries"]
            assert stages["correct"] == summary["arms"][arm]["correct"]


#: Per-question fields that may hold numbers: counts, costs, and times.
COUNT_FIELDS = {"calls", "prompt_tokens", "completion_tokens", "dollars", "seconds", "context_tokens", "context_chars"}


def records_of(model: str) -> list[dict]:
    lines = (OUTPUTS / "records" / f"numeric-answers.{model}.jsonl").read_text().splitlines()
    return [json.loads(line) for line in lines]


def test_every_record_file_has_one_line_per_question_and_arm(answers):
    for model in answers["models"]:
        records = records_of(model)
        assert len(records) == 150 * 4
        assert {r["arm"] for r in records} == {"closed_book", "plain", "table_aware", "gold_pages"}
        assert all(r["model"] == model for r in records)
        assert all("question" not in key or key == "question_id" for r in records for key in r)


def number_leaves(value, key=""):
    """Yield (key, number) for every number in a JSON value, outside count fields."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from number_leaves(v, k)
    elif isinstance(value, list):
        for v in value:
            yield from number_leaves(v, key)
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and key not in COUNT_FIELDS:
        yield key, value


def test_per_question_outputs_hold_verdicts_and_no_values(answers):
    # A reader's number equals the reference when correct, so neither is committed.
    for model, summary in answers["models"].items():
        for row in summary["per_query"].values():
            assert all(isinstance(v, str) for v in row.values())
        for record in records_of(model):
            assert record["answer"] == "" and record["gold_answer"] == ""
            assert list(number_leaves(record)) == []


def test_prose_records_carry_the_judges_refusals(answers):
    for model, summary in answers["models"].items():
        prose = summary["prose_model_labels"]
        for arm, declined in prose["declined"].items():
            rows = [r for r in records_of(model) if r["arm"] == arm and r["question_id"] not in summary["per_query"]]
            assert len(rows) == prose["queries"]
            assert sum(r["refused"] for r in rows) == declined
            assert not any(r["refused"] and r["correct"] for r in rows)


def test_the_single_run_arms_score_the_numeric_questions(answers):
    for summary in answers["models"].values():
        single = summary["single_run"]
        for arm in ("plain_pages", "plain_long"):
            row = single[arm]
            assert row["runs"] == 1
            assert row["queries"] == answers["numeric_queries"]
            assert sum(row["verdicts"].values()) == row["queries"]
            assert row["correct"] == row["verdicts"].get("correct", 0)
            assert row["correct_when_all_gold_shown"] <= min(row["correct"], row["all_gold_pages_shown"])
            assert row["every_gold_page_half_shown"] <= row["all_gold_pages_shown"]
        pages = single["plain_pages"]
        missing = pages["gold_page_missed_by_top_10"] + pages["gold_page_dropped_by_cap"]
        assert missing == pages["queries"] - pages["all_gold_pages_shown"]
        # The length control spends about as many characters as the pages do.
        chars, control = pages["mean_context_chars"], single["plain_long"]["mean_context_chars"]
        assert abs(chars - control) / chars < 0.1


# FinanceBench is licensed CC BY-NC 4.0, and the RI commits none of its reference
# values and none of its question, answer, or justification text. The tests below
# read the pinned annotations from the local corpus cache. CI fetches them with
# scripts/fetch_test_data.py, and there a missing file fails instead of skipping.

#: Suffixes of the text files the RI commits.
TEXT_SUFFIXES = {".py", ".md", ".ipynb", ".json", ".jsonl"}
#: Fields of the RI's outputs that hold counts, rates, lengths, costs, times, or
#: test statistics, and the arm and verdict names its counts are keyed by. A
#: number in any other field is compared with the references.
STATISTIC_KEYS = frozenset(
    {
        *COUNT_FIELDS,
        *("closed_book", "plain", "table_aware", "gold_pages", "plain_pages", "plain_long", "bm25", "dense"),
        *("correct", "abstained", "no_number", "range", "wrong_sign", "wrong_scale", "wrong_value"),
        *("percent_for_fraction", "evidence_missed", "answer_wrong_with_evidence", "declined"),
        *("accuracy", "difference", "low", "high", "mcnemar_p", "only_first", "only_second", "confidence"),
        *("numeric_queries", "queries", "queries_scored", "runs", "samples", "seed", "k", "model_calls"),
        *("all_gold_pages_shown", "correct_when_all_gold_shown", "every_gold_page_half_shown"),
        *("correct_when_every_gold_page_half_shown", "gold_page_missed_by_top_10", "gold_page_dropped_by_cap"),
        *("dropped_by_cap_and_correct_only_from_gold_pages", "mean_items_shown", "mean_context_chars"),
        *("mean_context_chars_all", "mean_prompt_tokens", "budget_chars", "max_chars", "depth"),
        *("plain_failure", "table_aware_failure", "only_plain_hits", "only_table_aware_hits", "plain_mrr"),
        *("table_aware_mrr", "plain_mean_chars", "plain_mean_chunks", "table_aware_mean_chars"),
        *("table_aware_mean_chunks", "first_relevant_rank", "reciprocal_rank_at_k", "chunks_in_budget"),
        *("chars_in_budget", "chunks", "filings", "documents", "pages", "tables", "failures", "parser_version"),
        *("retrieval_failure_rate", "hit_rate", "mrr", "ndcg_at_10", "recall_at_10", "attachment_rate"),
        *("attached_pairs", "cell_recoverable_rate", "cells_covered", "cells_ever_complete", "cells_never_complete"),
        *("chunk_cell_pairs", "header_only_pairs", "label_only_pairs", "neither_pairs", "numeric_cells"),
        "scored_cells",
    }
)
#: Words that make the integer before them a count of the RI's own things.
COUNT_NOUNS = (
    r"\s*(?:chunks?|pages?|tables?|cells?|questions?|filings?|characters?|chars|tokens?|words?|rows?|"
    r"replies|reply|arms?|runs?|calls?|documents?|PDFs?|process(?:es)?|minutes?|seconds?|hours?|"
    r"resamples|items?|MB|GB|KB|points?|places|models?|readers?|files?|workers|years?)\b"
)
#: A figure matches a reference written in thousands, as is, in thousandths, as
#: a percentage of a fraction, or as a fraction of a percentage.
SCALES = tuple(Decimal(s) for s in ("0.001", "1", "1000", "100", "0.01"))
_TOKEN = re.compile(r"(?<![\w.])(\$?)(\d[\d,_]*(?:\.\d+)?|\.\d+)")
#: Words in a quoted run of a longer text, and the fewest words a whole short
#: text needs. Shorter runs match stock phrases that many questions share.
RUN_WORDS = 8
MIN_WORDS = 5


def plain_form(value: Decimal) -> str:
    """Return a number's absolute value in plain decimal form."""
    return format(abs(value).normalize(), "f")


def common(value: Decimal) -> bool:
    """Return whether a figure is too common to identify a reference.

    Zero, a figure with one significant digit (7, 0.6, 20, or 3,000), and a
    year from 1900 to 2099 identify nothing.
    """
    value = abs(value)
    if value == 0 or len(value.normalize().as_tuple().digits) == 1:
        return True
    return value == value.to_integral_value() and 1900 <= value <= 2099


def figures(text: str, *, own_things: bool = True) -> list[tuple[str, Decimal]]:
    """Return the figures a text states, as written and as values, without common ones.

    Identifiers with a leading zero, and numbers that are part of a name
    (``gpt-oss-120b``, ``35B``, ``10-K``), are never figures. With
    ``own_things``, nor are counts over a total (``11/23``), counts of the RI's
    own things (``420 chunks``), and page numbers.
    """
    found = []
    for match in _TOKEN.finditer(text):
        token = match.group(2)
        start, end = match.span(2)
        before, after = text[max(0, start - 8) : start], text[end : end + 24]
        digits = token.replace(",", "").replace("_", "")
        if re.match(r"0\d", digits) or re.search(r"[A-Za-z]-$", before) or re.match(r"-[A-Za-z]", after):
            continue
        if re.search(r"(?:\{|\[:|')$", before):
            # A regex quantifier, a slice bound, or a two-digit year such as Jun'23.
            continue
        if re.match(r"[A-Za-z]", after) and not match.group(1) and "," not in token and "." not in token:
            continue
        if own_things and (re.search(r"/\s*$", before) or re.match(r"\s*/", after)):
            continue
        whole = "." not in digits
        if own_things and whole and (re.match(COUNT_NOUNS, after) or re.search(r"\bp(?:ages?|\.)?\s*$", before)):
            continue
        value = Decimal(digits)
        if not common(value):
            found.append((token, value))
    return found


def reference_figures(answers: Iterable[str]) -> set[str]:
    """Return every figure in the reference answers, without the common ones."""
    return {plain_form(value) for answer in answers for _, value in figures(answer, own_things=False)}


def matches_reference(value: Decimal, references: set[str]) -> bool:
    """Return whether a figure equals a reference figure at one of :data:`SCALES`."""
    return any(plain_form(value / scale) in references for scale in SCALES)


def leaves(value: Any, key: str = "", skip: str = "") -> Iterator[tuple[str, Any]]:
    """Yield (key, value) for each number and string, outside ``skip`` subtrees."""
    if isinstance(value, dict):
        for k, v in value.items():
            if k != skip:
                yield from leaves(v, k, skip)
    elif isinstance(value, list):
        for v in value:
            yield from leaves(v, key, skip)
    elif isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool)):
        yield key, value


def committed_files() -> list[Path]:
    """Return the RI's text files, without hidden folders or caches."""
    return sorted(
        path
        for path in RI.rglob("*")
        if path.is_file()
        and path.suffix in TEXT_SUFFIXES
        and not any(part.startswith(".") or part == "__pycache__" for part in path.relative_to(RI).parts)
    )


def readable_text(path: Path) -> str:
    """Return a file's text; for a notebook, its cells' sources and text outputs."""
    if path.suffix != ".ipynb":
        return path.read_text(encoding="utf-8")
    parts = []
    for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
        parts.append("".join(cell["source"]))
        for output in cell.get("outputs", []):
            parts.append("".join(output.get("text", "")))
            parts += ["".join(v) for k, v in output.get("data", {}).items() if k.startswith("text/")]
    return "\n".join(parts)


#: The RI's own figures that equal a reference figure at one of the five scales by
#: chance, by file: settings such as the 1,200-character chunk size and the 150
#: questions, and the rates and counts its docs quote from the outputs. Only these
#: values in these files are exempt, so a new collision fails until it is checked
#: and listed here.
OWN_FIGURES: dict[str, frozenset[str]] = {
    "01_ingestion_and_table_retrieval.ipynb": frozenset(
        {"0.013", "0.019", "0.022", "0.047", "0.053", "0.087", "0.143", "0.16", "0.308", "0.35", "0.66"}
        | {"12", "23", "26", "28", "42", "44", "47", "150", "160"}
    ),
    "CORPUS.md": frozenset({"12", "150"}),
    "README.md": frozenset(
        {"0.013", "0.019", "0.022", "0.16", "0.308", "0.66", "12", "23", "26", "28", "42", "47", "150", "12000"}
    ),
    "answer_numeric.py": frozenset({"12", "1200"}),
    "numeric_answers.py": frozenset({"16"}),
    "paired_retrieval.py": frozenset({"12", "1200", "12000"}),
    "score_table_retrieval.py": frozenset({"1200"}),
    "tests/test_paired_retrieval.py": frozenset({"1200", "12000"}),
}
# This file holds the list, so it quotes every value on it.
OWN_FIGURES["tests/test_outputs.py"] = frozenset().union(*OWN_FIGURES.values())


def leaked_figures(path: Path, references: set[str]) -> list[str]:
    """Return the figures in one committed file that equal a reference figure."""
    allowed = {plain_form(Decimal(v)) for v in OWN_FIGURES.get(path.relative_to(RI).as_posix(), ())}
    found = []
    if path.suffix in {".json", ".jsonl"}:
        lines = path.read_text(encoding="utf-8").splitlines() if path.suffix == ".jsonl" else [path.read_text()]
        for line in filter(str.strip, lines):
            for key, value in leaves(json.loads(line)):
                if isinstance(value, str):
                    found += [t for t, v in figures(value) if matches_reference(v, references)]
                elif key not in STATISTIC_KEYS and not common(Decimal(repr(value))):
                    found += [f"{key}={value}"] if matches_reference(Decimal(repr(value)), references) else []
        return found
    for token, value in figures(readable_text(path)):
        if matches_reference(value, references) and plain_form(value) not in allowed:
            found.append(token)
    return found


def words(text: str) -> list[str]:
    """Return a text's words, lowercased, with punctuation dropped."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).split()


def word_runs(tokens: Sequence[str], length: int) -> set[str]:
    """Return every run of ``length`` words."""
    return {" ".join(tokens[i : i + length]) for i in range(len(tokens) - length + 1)}


def reference_runs(records: Iterable[dict]) -> set[str]:
    """Return the eight-word runs of the annotations' text.

    A question, answer, or justification of five to seven words is kept whole.
    """
    found: set[str] = set()
    for record in records:
        for field in ("question", "answer", "justification"):
            tokens = words(str(record.get(field) or ""))
            if len(tokens) >= RUN_WORDS:
                found |= word_runs(tokens, RUN_WORDS)
            elif len(tokens) >= MIN_WORDS:
                found.add(" ".join(tokens))
    return found


def quoted_runs(text: str, runs: set[str]) -> set[str]:
    """Return the runs of a text that occur in the annotations."""
    tokens = words(text)
    return {run for n in range(MIN_WORDS, RUN_WORDS + 1) for run in word_runs(tokens, n) if run in runs}


@pytest.fixture(scope="module")
def annotations() -> list[dict]:
    found = sorted(cache_dir(None).glob(FINANCEBENCH_OPEN_SOURCE.name + "*"))
    if not found:
        message = "the FinanceBench annotations are not in the corpus cache: run scripts/fetch_test_data.py"
        if os.environ.get("CI"):
            pytest.fail(message)
        pytest.skip(message)
    payload = found[0].read_bytes()
    assert hashlib.sha256(payload).hexdigest() == FINANCEBENCH_OPEN_SOURCE.sha256, "not the pinned annotations"
    return [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]


def test_no_committed_number_equals_a_financebench_reference(annotations):
    """Fail if a number the RI commits equals a figure in any reference, prose included.

    Every number in every committed text and JSON field is compared at the five
    scales, except common figures, JSON count and statistic fields, the names and
    identifiers that :func:`figures` sets aside, and :data:`OWN_FIGURES`.
    """
    references = reference_figures(r["answer"] for r in annotations)
    assert len(references) > 100
    leaked = {path.relative_to(RI).as_posix(): leaked_figures(path, references) for path in committed_files()}
    assert {name: found for name, found in leaked.items() if found} == {}


def test_every_listed_own_figure_is_still_in_its_file(annotations):
    references = reference_figures(r["answer"] for r in annotations)
    for name, listed in OWN_FIGURES.items():
        found = {plain_form(v) for _, v in figures(readable_text(RI / name)) if matches_reference(v, references)}
        assert {plain_form(Decimal(v)) for v in listed} <= found, name


def test_every_result_file_names_its_model():
    for path in sorted(OUTPUTS.glob("*.json")):
        block = json.loads(path.read_text()).get("produced_by")
        assert isinstance(block, dict) and "model" in block, path.name
        assert block["model"] is not None or block.get("model_calls") == 0, path.name


def test_no_committed_file_quotes_financebench_text(annotations):
    runs = reference_runs(annotations)
    for path in committed_files():
        assert quoted_runs(readable_text(path), runs) == set(), path.name


def test_the_scan_finds_a_planted_reference_at_each_scale():
    references = reference_figures(["$4812.00", "The margin was 6.1%, up 3 points in FY2031.", "Yes"])
    assert references == {"4812", "6.1"}
    for planted in ("$4,812 million", "$4.812 billion", "4,812,000", "0.061", "610"):
        assert [t for t, v in figures(planted) if matches_reference(v, references)], planted
    assert [t for t, v in figures("4.81 and 6.3") if matches_reference(v, references)] == []


def test_names_identifiers_and_own_counts_are_not_figures():
    references = reference_figures(["37 stores", "140 days", "470 units", "29 sites", "59 branches", "6.7 times"])
    assert references == {"37", "140", "470", "29", "59", "6.7"}
    for text in ("Qwen3_6-37B-A3B", "gpt-oss-140b", "gemini-6.7-flash-lite", "AMD_2022_10K::0470", "29/57"):
        assert [t for t, v in figures(text) if matches_reference(v, references)] == [], text
    for text in ("470 chunks", "page 59", "37B"):
        assert [t for t, v in figures(text) if matches_reference(v, references)] == [], text


def test_the_text_scan_finds_a_planted_question_and_a_short_answer():
    runs = reference_runs(
        [
            {"question": "What was ACME's widget revenue in FY2031 in USD millions, to the nearest million?"},
            {"question": "Did ACME cut its quarterly dividend?", "answer": "No, ACME kept its quarterly dividend."},
        ]
    )
    assert quoted_runs("We asked what was ACME's widget revenue in FY2031 in USD millions.", runs)
    assert quoted_runs("A reader replied: no, ACME kept its quarterly dividend.", runs)
    assert quoted_runs("ACME's widget revenue rose.", runs) == set()

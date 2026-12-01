"""Load ConvFinQA and turn it into a retrieval corpus plus replayable conversations.

ConvFinQA ships each conversation *with* its gold report page, which makes it a
reading-comprehension benchmark. To make it a RAG benchmark we pool every unique
page from train + dev into one corpus and make the system find the right page
itself. Conversations come from ``dev.json`` (421 conversations, 1,490 turns).

Data lives outside the repository (default ``~/team/convfinqa``) so it never
gets committed to the public fork. Licence: MIT, keep the notice
(https://github.com/czyssrs/ConvFinQA).
"""

from __future__ import annotations

import io
import json
import os
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DATA_URL = "https://github.com/czyssrs/ConvFinQA/raw/cf3eed2d5984960bf06bb8145bcea5e80b0222a6/data.zip"
DATA_SHA256 = "d764271fae60d81b62e6d58dfc481807ebc8cfbcd633811241723c4a2101072a"
DEFAULT_DIR = Path(os.environ.get("CONVFINQA_DIR", "~/team/convfinqa")).expanduser()

ABSTAIN = "ABSTAIN"
_YEAR = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


# --------------------------------------------------------------------------- #
# Records
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Page:
    """One report page: the unit of retrieval judgment."""

    page_id: str  # e.g. "JKHY/2009/page_28.pdf"
    company: str  # ticker, e.g. "JKHY"
    year: str  # report year from the filename
    pre_text: tuple[str, ...]
    table: tuple[tuple[str, ...], ...]
    post_text: tuple[str, ...]

    @property
    def header(self) -> str:
        page_no = self.page_id.rsplit("page_", 1)[-1].removesuffix(".pdf")
        return f"[{self.company} {self.year} annual report, page {page_no}]"

    def table_markdown(self) -> str:
        if not self.table:
            return ""
        width = max(len(r) for r in self.table)
        rows = [list(r) + [""] * (width - len(r)) for r in self.table]
        out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
        out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        return "\n".join(out)

    def table_rows_as_facts(self) -> list[str]:
        """Serialise each row as 'row label | column header: value; ...'.

        Keeps every number next to its row label and column header, which is
        the table-aware chunking idea from RI #3, done without Docling.
        """
        if len(self.table) < 2:
            return [" ; ".join(self.table[0])] if self.table else []
        headers = list(self.table[0])
        facts = []
        for row in self.table[1:]:
            label, cells = row[0], row[1:]
            parts = []
            for j, cell in enumerate(cells, start=1):
                col = headers[j] if j < len(headers) else f"col{j}"
                if cell.strip():
                    parts.append(f"{col.strip() or f'col{j}'}: {cell.strip()}")
            facts.append(f"{label.strip()} | " + " ; ".join(parts))
        return facts

    def full_text(self) -> str:
        """The page as an LLM should read it: header, text, markdown table, text."""
        return "\n\n".join(
            p
            for p in (
                self.header,
                " ".join(self.pre_text),
                self.table_markdown(),
                " ".join(self.post_text),
            )
            if p
        )


@dataclass
class Turn:
    question: str
    gold: float | str  # number, "yes"/"no", or ABSTAIN for a constructed null turn
    program: str = ""


@dataclass
class Conversation:
    conv_id: str
    page_id: str
    company: str
    turns: list[Turn] = field(default_factory=list)
    is_null: bool = False


# --------------------------------------------------------------------------- #
# Download + load
# --------------------------------------------------------------------------- #
def ensure_data(data_dir: Path = DEFAULT_DIR) -> Path:
    """Download and unpack ConvFinQA once; return the folder holding the JSON files."""
    target = data_dir / "data"
    if (target / "dev.json").exists():
        return target
    data_dir.mkdir(parents=True, exist_ok=True)
    print(f"downloading ConvFinQA to {data_dir} ...")
    raw = urllib.request.urlopen(DATA_URL, timeout=120).read()  # noqa: S310 - pinned URL
    import hashlib

    digest = hashlib.sha256(raw).hexdigest()
    if digest != DATA_SHA256:
        raise RuntimeError(f"ConvFinQA zip digest changed ({digest}); stop and check upstream")
    zipfile.ZipFile(io.BytesIO(raw)).extractall(data_dir)
    (data_dir / "SOURCE.md").write_text(
        "ConvFinQA (EMNLP 2022), MIT licence, https://github.com/czyssrs/ConvFinQA\n"
        f"Pinned commit cf3eed2, sha256 {DATA_SHA256}\n"
    )
    return target


def _page_from_entry(entry: dict[str, Any]) -> Page:
    company, year = entry["filename"].split("/")[:2]
    return Page(
        page_id=entry["filename"],
        company=company,
        year=year,
        pre_text=tuple(entry["pre_text"]),
        # FinQA's normalised table: rectangular, numbers as the gold programs use them.
        table=tuple(tuple(r) for r in entry["table"]),
        post_text=tuple(entry["post_text"]),
    )


def load(data_dir: Path = DEFAULT_DIR) -> tuple[dict[str, Page], list[Conversation]]:
    """Return (pooled pages from train+dev, dev conversations)."""
    folder = ensure_data(data_dir)
    train = json.loads((folder / "train.json").read_text())
    dev = json.loads((folder / "dev.json").read_text())

    pages: dict[str, Page] = {}
    for entry in train + dev:
        pages.setdefault(entry["filename"], _page_from_entry(entry))

    conversations = []
    for entry in dev:
        ann = entry["annotation"]
        company = entry["filename"].split("/")[0]
        turns = [
            Turn(q, a if isinstance(a, str) else float(a), p)
            for q, a, p in zip(ann["dialogue_break"], ann["exe_ans_list"], ann["turn_program"])
        ]
        conversations.append(Conversation(entry["id"], entry["filename"], company, turns))
    return pages, conversations


# --------------------------------------------------------------------------- #
# Null (unanswerable) turns for abstention testing
# --------------------------------------------------------------------------- #
def make_null_conversations(
    conversations: list[Conversation],
    pages: dict[str, Page],
    fraction: float = 0.25,
    seed: int = 13,
) -> list[Conversation]:
    """Build single-turn questions whose answer is not in the company's filings.

    Take a first-turn question that names a year, and swap the year for one
    that appears on *none* of that company's pages. The metric exists, the
    company is right, the year is wrong: the realistic way a customer asks for
    something the documents do not hold. A good system abstains.
    """
    rng = random.Random(seed)
    company_years: dict[str, set[str]] = {}
    for p in pages.values():
        text = p.full_text()
        company_years.setdefault(p.company, set()).update(_YEAR.findall(text))

    pool = [c for c in conversations if _YEAR.search(c.turns[0].question)]
    rng.shuffle(pool)
    out = []
    for conv in pool[: int(len(conversations) * fraction)]:
        q = conv.turns[0].question
        seen = company_years.get(conv.company, set())
        years = sorted(int(y) for y in _YEAR.findall(q))
        for shift in (-12, -15, -18, 25, 30):
            new_year = str(min(years) + shift)
            if new_year not in seen:
                break
        else:
            continue
        nq = _YEAR.sub(new_year, q, count=1)
        out.append(
            Conversation(f"NULL_{conv.conv_id}", conv.page_id, conv.company, [Turn(nq, ABSTAIN)], True)
        )
    return out

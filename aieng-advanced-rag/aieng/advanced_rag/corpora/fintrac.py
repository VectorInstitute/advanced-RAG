"""FINTRAC strategic intelligence publications as a cross-document corpus.

FINTRAC publishes its strategic intelligence (operational alerts, special
bulletins, operational briefs, sectoral and geographic advisories and
assessments) as HTML pages listed by a JSON index behind
https://fintrac-canafe.canada.ca/intel/sintel-eng. This module turns those pages
into section-level passages and resolves a committed question set against them.

Rights boundary. The pages are Crown copyright under the Government of Canada
terms (https://www.canada.ca/en/transparency/terms.html): non-commercial
reproduction is permitted with attribution and a link to the source, and
commercial redistribution needs written permission. Article text is therefore
never committed. :func:`build_snapshot` fetches the pages into the local corpus
cache; the repository holds only a manifest of per-document digests and the
questions, whose evidence is a short locator phrase per supporting document.

The pages are live and change without notice, so there is no immutable source
URL to pin. The manifest pins the *extracted text* of each page instead: a
snapshot whose digests differ from the manifest is refused unless the caller
opts into drift, and question evidence that no longer resolves is an error.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
import unicodedata
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from .musique import Passage
from .sources import Licence, cache_dir


BASE_URL = "https://fintrac-canafe.canada.ca"
INDEX_URL = f"{BASE_URL}/intel/sintel-eng.json"

#: Bump when extraction or chunking changes; passage IDs and digests depend on it.
PARSER_VERSION = "fintrac-html-v1"

#: Passages longer than this are split at line, then sentence, boundaries.
MAX_PASSAGE_CHARS = 1500

FINTRAC_LICENCE = Licence(
    name="Government of Canada terms and conditions (Crown copyright)",
    url="https://www.canada.ca/en/transparency/terms.html",
    permits_commercial_use=False,
    attribution=(
        "Contains information from FINTRAC strategic intelligence publications, "
        "Financial Transactions and Reports Analysis Centre of Canada, "
        "https://fintrac-canafe.canada.ca/intel/sintel-eng. Reproduced copies "
        "are not official versions."
    ),
    notes=(
        "Non-commercial reproduction is permitted with due diligence on "
        "accuracy, the full title and author, and a link to the source. "
        "Commercial redistribution requires prior written permission from the "
        "copyright administrator. Article text stays in the local cache."
    ),
)

#: Section headings that carry contact details or navigation, not content.
DROPPED_SECTIONS = frozenset({"contact fintrac", "on this page"})

_SKIP_TAGS = frozenset({"script", "style", "nav", "sup", "template", "noscript", "svg"})
_SKIP_CLASSES = frozenset({"wb-fnote", "pagedetails", "wb-inv", "gc-dwnld-lnk"})
_SKIP_IDS = frozenset({"wb-dtmd"})
_BLOCK_TAGS = frozenset(
    {
        "p", "li", "dt", "dd", "td", "th", "caption", "figcaption", "blockquote",
        "div", "aside", "section", "ul", "ol", "dl", "table", "tr", "figure",
    }
)  # fmt: skip
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
_VOID = frozenset(
    {
        "br",
        "img",
        "hr",
        "input",
        "meta",
        "link",
        "source",
        "wbr",
        "area",
        "col",
        "embed",
    }
)


@dataclass(frozen=True)
class Publication:
    """One row of FINTRAC's strategic intelligence index."""

    slug: str
    url: str
    title: str
    kind: str
    topics: tuple[str, ...]
    published: str


@dataclass(frozen=True)
class Section:
    """A level-2 section: its heading and its text lines, in page order."""

    heading: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class FintracQuestion:
    """A committed question with passage-level supports resolved at load time."""

    question_id: str
    question: str
    answers: tuple[str, ...]
    category: str
    kind: str
    split: str
    documents: tuple[str, ...]
    supporting_ids: tuple[str, ...]
    items: tuple[str, ...] = ()
    answer_check: str = ""

    @property
    def is_answerable(self) -> bool:
        """Null questions have no answer and no supporting passages."""
        return bool(self.answers)


@dataclass
class Snapshot:
    """Extracted publications and passages from one fetch of the live site."""

    fetched_at: str
    publications: list[Publication]
    passages: list[Passage]
    digests: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Text normalization and the index
# ---------------------------------------------------------------------------


def normalize(text: str) -> str:
    """Return text in the form anchors are matched against.

    NFKC, typographic quotes and dashes folded to ASCII, whitespace collapsed,
    lower case. Applied to both sides of every anchor comparison.
    """
    text = unicodedata.normalize("NFKC", text)
    text = re.sub("[‘’‛′]", "'", text)
    text = re.sub("[“”]", '"', text)
    text = re.sub("[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text)).strip()


def slug_for(href: str) -> str:
    """``/intel/operation/rf-eng`` -> ``operation/rf``."""
    path = href.split("#", maxsplit=1)[0].split("?", maxsplit=1)[0]
    match = re.fullmatch(
        r"(?:https://fintrac-canafe\.canada\.ca)?/intel/(.+?)-eng", path
    )
    if not match:
        raise ValueError(f"unexpected FINTRAC publication link: {href}")
    return match.group(1)


def parse_index(payload: bytes) -> list[Publication]:
    """Parse the DataTables JSON behind the strategic intelligence page."""
    rows = json.loads(payload)["data"]
    publications = []
    for row in rows:
        link = row["Title of publication"]
        href = re.search(r"href=['\"]([^'\"]+)['\"]", link)
        if not href:
            raise ValueError(f"index row has no link: {link!r}")
        slug = slug_for(href.group(1))
        publications.append(
            Publication(
                slug=slug,
                url=f"{BASE_URL}/intel/{slug}-eng",
                title=_clean(re.sub(r"<[^>]+>", "", link)),
                kind=_clean(row["Type of publication"]),
                topics=tuple(
                    _clean(t) for t in row["Topic(s)"].split(";") if t.strip()
                ),
                published=_clean(row["Date published"]),
            )
        )
    if len({p.slug for p in publications}) != len(publications):
        raise ValueError("duplicate publications in the FINTRAC index")
    return sorted(publications, key=lambda p: p.slug)


# ---------------------------------------------------------------------------
# HTML extraction
# ---------------------------------------------------------------------------


class _MainText(HTMLParser):
    """Collect heading and block text from ``<main>``, skipping page furniture."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.depth_in_main = 0
        self.skip_depth = 0
        self.stack: list[tuple[str, bool]] = []
        self.items: list[tuple[int, str]] = []  # (heading level or 0 for text, text)
        self.buffer: list[str] = []
        self.heading: int = 0

    def _flush(self) -> None:
        text = _clean("".join(self.buffer))
        self.buffer = []
        if text:
            self.items.append((self.heading, text))

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br" and self.depth_in_main and not self.skip_depth:
                self.buffer.append(" ")
            return
        attributes = dict(attrs)
        if tag == "main":
            self.depth_in_main += 1
        classes = set((attributes.get("class") or "").split())
        skip = bool(
            self.depth_in_main
            and (
                tag in _SKIP_TAGS
                or classes & _SKIP_CLASSES
                or attributes.get("id") in _SKIP_IDS
            )
        )
        self.stack.append((tag, skip))
        if skip:
            self.skip_depth += 1
            return
        if not self.depth_in_main or self.skip_depth:
            return
        if tag in _HEADINGS:
            self._flush()
            self.heading = _HEADINGS[tag]
        elif tag in _BLOCK_TAGS:
            self._flush()

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID:
            return
        if not any(open_tag == tag for open_tag, _ in self.stack):
            return  # stray end tag
        # Tolerate unclosed tags: pop until the matching open tag.
        while self.stack:
            open_tag, skip = self.stack.pop()
            if skip:
                self.skip_depth -= 1
            if open_tag == tag:
                break
        if not self.depth_in_main or self.skip_depth:
            if tag == "main" and self.depth_in_main:
                self.depth_in_main -= 1
            return
        if tag in _HEADINGS:
            self._flush()
            self.heading = 0
        elif tag in _BLOCK_TAGS:
            self._flush()
        if tag == "main":
            self._flush()
            self.depth_in_main -= 1

    def handle_data(self, data: str) -> None:
        if self.depth_in_main and not self.skip_depth:
            self.buffer.append(data)


def extract_sections(html: str) -> tuple[str, list[Section]]:
    """Return the page's ``<h1>`` and its level-2 sections, furniture removed.

    Text before the first ``<h2>`` becomes an "Overview" section. Deeper
    headings stay inside their section as lines. Footnotes, footnote markers,
    the PDF download box, screen-reader-only text and the page details are
    dropped; callout boxes (``aside.well``) are kept because they carry content.
    """
    parser = _MainText()
    parser.feed(html)
    parser.close()
    parser._flush()
    title = next((text for level, text in parser.items if level == 1), "")
    sections: list[Section] = []
    heading, lines = "Overview", []
    for level, text in parser.items:
        if level == 1:
            continue
        if level == 2:
            if lines:
                sections.append(Section(heading, tuple(lines)))
            heading, lines = text, []
        else:
            lines.append(text)
    if lines:
        sections.append(Section(heading, tuple(lines)))
    sections = [s for s in sections if normalize(s.heading) not in DROPPED_SECTIONS]
    if not title or not sections:
        raise ValueError("page has no <main> heading or content")
    return title, sections


def _split_long(line: str, limit: int) -> list[str]:
    if len(line) <= limit:
        return [line]
    pieces, current = [], ""
    for sentence in re.split(r"(?<=[.;:!?])\s+", line):
        if current and len(current) + 1 + len(sentence) > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


def chunk_sections(
    publication: Publication,
    page_title: str,
    sections: Sequence[Section],
    *,
    limit: int = MAX_PASSAGE_CHARS,
) -> list[Passage]:
    """Split sections into passages of at most ``limit`` characters at line boundaries.

    Passage IDs are ``fintrac::<slug>::<nnn>`` in page order. The title carries
    the page title and section heading so a passage read alone keeps its context.
    """
    passages: list[Passage] = []
    for section in sections:
        lines = [piece for line in section.lines for piece in _split_long(line, limit)]
        current: list[str] = []
        for line in lines:
            if current and sum(len(x) + 1 for x in current) + len(line) > limit:
                passages.append(
                    _passage(
                        publication, page_title, section.heading, current, len(passages)
                    )
                )
                current = []
            current.append(line)
        if current:
            passages.append(
                _passage(
                    publication, page_title, section.heading, current, len(passages)
                )
            )
    return passages


def _passage(
    publication: Publication,
    page_title: str,
    heading: str,
    lines: list[str],
    index: int,
) -> Passage:
    title = page_title if heading == "Overview" else f"{page_title} - {heading}"
    return Passage(f"fintrac::{publication.slug}::{index:03d}", title, "\n".join(lines))


def document_digest(passages: Iterable[Passage]) -> str:
    """SHA-256 over a document's passage IDs, titles and normalized text."""
    h = hashlib.sha256()
    for p in passages:
        h.update(f"{p.passage_id}\x1f{p.title}\x1f{normalize(p.text)}\x1e".encode())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Fetching, snapshots and the manifest
# ---------------------------------------------------------------------------


def _download(url: str, *, timeout: float = 60.0) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "aieng-advanced-rag corpus builder"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload: bytes = response.read()
    return payload


def build_snapshot(
    *,
    download: Callable[[str], bytes] = _download,
    delay_seconds: float = 1.0,
    slugs: Iterable[str] | None = None,
) -> Snapshot:
    """Fetch the index and every listed page, returning extracted passages.

    ``delay_seconds`` spaces requests out; the site is a government service.
    """
    publications = parse_index(download(INDEX_URL))
    if slugs is not None:
        wanted = set(slugs)
        publications = [p for p in publications if p.slug in wanted]
    passages: list[Passage] = []
    digests: dict[str, str] = {}
    for i, publication in enumerate(publications):
        if i and delay_seconds:
            time.sleep(delay_seconds)
        page_title, sections = extract_sections(
            download(publication.url).decode("utf-8", errors="replace")
        )
        chunked = chunk_sections(publication, page_title, sections)
        digests[publication.slug] = document_digest(chunked)
        passages.extend(chunked)
    return Snapshot(
        datetime.now(timezone.utc).isoformat(timespec="seconds"),
        publications,
        passages,
        digests,
    )


def snapshot_path(dest: Path | None = None) -> Path:
    """Where the extracted snapshot lives in the local corpus cache."""
    return cache_dir(dest) / "fintrac" / "snapshot.json"


def write_snapshot(snapshot: Snapshot, path: Path) -> None:
    """Write the snapshot (contains article text: local cache only)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "parser_version": PARSER_VERSION,
        "fetched_at": snapshot.fetched_at,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "publications": [asdict(p) for p in snapshot.publications],
        "passages": [asdict(p) for p in snapshot.passages],
        "digests": snapshot.digests,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")


def read_snapshot(path: Path) -> Snapshot:
    """Read a snapshot written by :func:`write_snapshot`."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("parser_version") != PARSER_VERSION:
        raise ValueError(
            f"snapshot parser {payload.get('parser_version')!r} differs from {PARSER_VERSION!r}; rebuild it"
        )
    publications = [
        Publication(**{**p, "topics": tuple(p["topics"])})
        for p in payload["publications"]
    ]
    passages = [Passage(**p) for p in payload["passages"]]
    return Snapshot(payload["fetched_at"], publications, passages, payload["digests"])


def manifest_from(snapshot: Snapshot) -> dict[str, Any]:
    """Return the committable manifest: metadata and digests, no article text."""
    counts: dict[str, int] = {}
    for p in snapshot.passages:
        slug = p.passage_id.split("::")[1]
        counts[slug] = counts.get(slug, 0) + 1
    return {
        "parser_version": PARSER_VERSION,
        "fetched_at": snapshot.fetched_at,
        "index_url": INDEX_URL,
        "licence": asdict(FINTRAC_LICENCE),
        "documents": [
            {
                **asdict(p),
                "passages": counts.get(p.slug, 0),
                "text_sha256": snapshot.digests[p.slug],
            }
            for p in snapshot.publications
        ],
    }


def check_against_manifest(
    snapshot: Snapshot, manifest: dict[str, Any], *, allow_drift: bool = False
) -> list[str]:
    """Return the slugs whose extracted text differs from the manifest.

    Raises unless ``allow_drift``: a changed page can silently invalidate answers.
    """
    if manifest.get("parser_version") != PARSER_VERSION:
        raise ValueError(
            "manifest was written by a different parser version; re-pin it"
        )
    pinned = {d["slug"]: d["text_sha256"] for d in manifest["documents"]}
    drift = sorted(
        {s for s in pinned if snapshot.digests.get(s) != pinned[s]}
        | (set(snapshot.digests) - set(pinned))
    )
    if drift and not allow_drift:
        raise ValueError(
            "FINTRAC pages changed since the manifest was pinned: "
            + ", ".join(drift)
            + ". Re-check the affected questions, then re-pin with build_fintrac_corpus.py --pin."
        )
    return drift


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------


def resolve_anchor(anchor: str, passages: Sequence[Passage]) -> list[str]:
    """Return the passage IDs holding the first occurrence of ``anchor``.

    One passage normally; two when a sentence-level split put the anchor across
    a passage boundary. Empty when the anchor is not in the document.
    """
    needle = normalize(anchor)
    for p in passages:
        if needle in normalize(p.text):
            return [p.passage_id]
    for a, b in zip(passages, passages[1:]):
        if needle in normalize(f"{a.text} {b.text}"):
            return [a.passage_id, b.passage_id]
    return []


def load_questions(
    path: Path,
    passages: Sequence[Passage],
    *,
    split: str | None = None,
    include_null: bool = True,
) -> list[FintracQuestion]:
    """Resolve the committed question file against extracted passages.

    Every evidence anchor must resolve inside its named document; unresolved
    anchors raise with the question IDs so a changed page is caught at load.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    by_doc: dict[str, list[Passage]] = {}
    for p in passages:
        by_doc.setdefault(p.passage_id.split("::")[1], []).append(p)
    questions, missing = [], []
    for row in payload["questions"]:
        # "cross-split" questions span both publication partitions; they load
        # only when no split is requested.
        if split is not None and row["split"] != split:
            continue
        if not include_null and not row["answers"]:
            continue
        supports: list[str] = []
        for evidence in row["evidence"]:
            found = resolve_anchor(
                evidence["anchor"], by_doc.get(evidence["document"], [])
            )
            if not found:
                missing.append(f"{row['id']} -> {evidence['document']}")
            supports.extend(found)
        if bool(row["answers"]) != bool(row["evidence"]):
            raise ValueError(
                f"{row['id']}: answerable questions need evidence and nulls need none"
            )
        questions.append(
            FintracQuestion(
                question_id=row["id"],
                question=row["question"],
                answers=tuple(row["answers"]),
                category=row["category"],
                kind=row["type"],
                split=row["split"],
                documents=tuple(row["documents"]),
                supporting_ids=tuple(dict.fromkeys(supports)),
                items=tuple(row.get("items", ())),
                answer_check=row.get("answer_check", ""),
            )
        )
    if missing:
        raise ValueError(
            "question evidence does not resolve in the snapshot: " + "; ".join(missing)
        )
    return questions


def questions_sha256(path: Path) -> str:
    """Digest of the committed question file, recorded in run provenance."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# List answers and the answer audit
# ---------------------------------------------------------------------------


def squash(text: str) -> str:
    """Normalize and keep only letters and digits, for item matching."""
    return re.sub(r"[^a-z0-9]", "", normalize(text))


def item_recall(answer: str, items: Sequence[str]) -> float:
    """Return the share of required ``items`` that ``answer`` names.

    Matching ignores case, punctuation, spacing and ``#``/``*`` prefixes, so
    "#ProjectLEGION" names the item "LEGION" and "high risk exchanges" names
    "high-risk exchange". Questions without items score 1.0 for any answer.
    """
    if not items:
        return 1.0
    text = squash(answer)
    return sum(squash(item) in text for item in items) / len(items)


def audit_answers(path: Path, snapshot: Snapshot, *, window: int = 1) -> list[str]:
    """Check each answer against its evidence; return problems, empty if none.

    The check depends on the question's ``answer_check``:

    * ``span``: an accepted answer appears in a passage holding an anchor or in
      one of its ``window`` neighbours.
    * ``items``: every required item appears in those passages or in the title
      of an evidence publication.
    * ``title``: every required item appears in an evidence publication title.
    * ``derived``: the answer is reasoned from the evidence (an order, a
      comparison, yes or no) and is reviewed by hand, so it is skipped here.
    """
    questions = load_questions(path, snapshot.passages)
    position = {p.passage_id: i for i, p in enumerate(snapshot.passages)}
    titles = {p.slug: p.title for p in snapshot.publications}
    problems = []
    for q in questions:
        if not q.answers or q.answer_check == "derived":
            continue
        nearby: set[int] = set()
        for pid in q.supporting_ids:
            i = position[pid]
            nearby.update(range(max(0, i - window), i + window + 1))
        texts = [
            f"{snapshot.passages[i].title} {snapshot.passages[i].text}"
            for i in sorted(nearby)
            if i < len(snapshot.passages)
            and snapshot.passages[i].passage_id.split("::")[1] in q.documents
        ]
        doc_titles = [titles.get(d, "") for d in q.documents]
        if q.answer_check == "span":
            haystack = normalize(" ".join(texts))
            if not any(normalize(a) in haystack for a in q.answers):
                problems.append(
                    f"{q.question_id}: no accepted answer near its evidence"
                )
        elif q.answer_check in ("items", "title"):
            pool = doc_titles if q.answer_check == "title" else [*texts, *doc_titles]
            squashed = [squash(t) for t in pool]
            for item in q.items:
                if not any(squash(item) in t for t in squashed):
                    problems.append(
                        f"{q.question_id}: item {item!r} not in its evidence"
                    )
        else:
            problems.append(f"{q.question_id}: unknown answer_check {q.answer_check!r}")
    return problems

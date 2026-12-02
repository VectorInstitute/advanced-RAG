"""Turn a saved ACO page into clean text sections.

A deliberately small replacement for ``aco-sync/v3/pagetext.py`` and
``extract_html.py`` (about 1,300 lines tied to Postgres and the platform's chunk
schema). It keeps the main content in page order, split under its headings, and
drops navigation, scripts and consent chrome. Accordion and tab panes are plain
HTML on ACO, so they are read in place. Pages that only fill in after
JavaScript runs are reported as shells rather than indexed empty.
"""

from __future__ import annotations

import re
from typing import Any

_NOISE_TAGS = ("script", "style", "noscript", "template", "svg", "form", "nav", "header", "footer")
_NOISE_SELECTORS = "#iOSMessage, .messageContainer, .bookingmagnet, [aria-hidden='true']"
_BLOCKS = ("p", "li", "td", "th", "dt", "dd", "blockquote", "figcaption")
_HEADINGS = ("h1", "h2", "h3", "h4", "h5", "h6")


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _main(soup):
    return soup.find("main") or soup.body or soup


def looks_like_shell(html: str, *, min_text: int = 8000, min_paragraphs: int = 20) -> bool:
    """200 OK, rendered by JavaScript, carrying no prose to index.

    A page is a shell when it has both little text and few paragraphs. A short
    page is not a shell, so ``short_but_real`` is the second opinion.
    """
    if not html or len(html) < 1200:
        return True
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    links = len(soup.find_all("a", href=True))
    paragraphs = len(soup.find_all("p"))
    for tag in soup(["script", "style", "noscript"]):
        tag.extract()
    text = " ".join(soup.get_text().split())
    if len(text) < 800 and links < 5:
        return True
    return len(text) < min_text and paragraphs < min_paragraphs


def short_but_real(html: str, *, min_chars: int = 1000) -> bool:
    """A page ``looks_like_shell`` calls thin that is simply short (real policy in <main>)."""
    if not html:
        return False
    from bs4 import BeautifulSoup

    main = BeautifulSoup(html, "lxml").find("main")
    if main is None:
        return False
    for tag in main(["script", "style", "noscript", "template"]):
        tag.extract()
    for tag in main.select("#iOSMessage, .messageContainer, .bookingmagnet"):
        tag.extract()
    text = _clean(main.get_text(" "))
    return len(text) >= min_chars and not text.lower().startswith("loading")


def is_usable(html: str) -> bool:
    """Real content: not a shell, or a short page that nonetheless has real prose."""
    return not looks_like_shell(html) or short_but_real(html)


def extract_page(html: str, url: str = "") -> dict[str, Any]:
    """``{url, title, sections: [{heading, text}], text}`` for one page.

    Sections follow heading order; text before the first heading goes under the
    page title. Repeated lines (a label repeated by a screen-reader span) are
    dropped within a section.
    """
    from bs4 import BeautifulSoup, Tag

    soup = BeautifulSoup(html or "", "lxml")
    root = _main(soup)
    for tag in root(list(_NOISE_TAGS)):
        tag.decompose()
    for tag in root.select(_NOISE_SELECTORS):
        tag.decompose()

    h1 = root.find("h1") or soup.find("h1")
    title = _clean(h1.get_text(" ")) if h1 else _clean(soup.title.get_text(" ")) if soup.title else ""

    sections: list[dict[str, str]] = []
    heading, lines = title, []

    def flush() -> None:
        body = [line for i, line in enumerate(lines) if line and line not in lines[:i]]
        if body:
            sections.append({"heading": heading, "text": "\n".join(body)})

    def walk(node: Tag) -> None:
        nonlocal heading, lines
        for child in node.children:
            if not isinstance(child, Tag):
                continue
            if child.name in _HEADINGS:
                text = _clean(child.get_text(" "))
                if text:
                    flush()
                    heading, lines = text, []
            elif child.name in _BLOCKS and not child.find(list(_BLOCKS)):
                # Leaf blocks only, so a <li> holding a <p> is read once.
                text = _clean(child.get_text(" "))
                if text:
                    lines.append(text)
            else:
                walk(child)

    walk(root)
    flush()
    text = "\n\n".join(f"{s['heading']}\n{s['text']}" if s["heading"] else s["text"] for s in sections)
    return {"url": url, "title": title, "sections": sections, "text": text}

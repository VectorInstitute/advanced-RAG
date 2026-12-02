"""The crawl itself: seeds, breadth-first link following, checkpointed to disk.

Ported from ``aco-sync/v3/discover.py`` without the refresh/ETag logic, browser
rendering, EN/FR sibling scheduling or inventory classes. Each page is fetched
once and its HTML is kept gzipped, so extraction never fetches again. One JSON
line per URL in ``pages.jsonl`` is the checkpoint: a re-run skips every URL
already settled and rebuilds the frontier from the saved HTML, so an interrupted
crawl resumes where it stopped.

Politeness: 2 workers sharing one 2.5 s per-request budget per host, robots.txt
obeyed, and the per-host interval doubles while the site is refusing us.
"""

from __future__ import annotations

import datetime as dt
import gzip
import hashlib
import json
import threading
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

from .extract import is_usable
from .http import HostLimiter, Robots, http_get, looks_blocked, redirect_target
from .scope import SiteProfile

#: Outcomes that settle a URL. ``throttled`` is retried on the next run.
FINAL = ("ok", "redirect", "not-found", "robots-disallowed", "error", "shell")


def html_name(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest() + ".html.gz"


def links_in(html: str, base: str, profile: SiteProfile) -> list[str]:
    """In-scope links in the live markup. Commented-out anchors are not followed."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "lxml")
    found = {profile.normalise(urljoin(base, a["href"])) for a in soup.find_all("a", href=True)}
    return sorted(link for link in found if profile.in_scope(link))


class Crawler:
    def __init__(
        self,
        profile: SiteProfile,
        out_dir: Path | str,
        *,
        workers: int = 2,
        delay_seconds: float = 2.5,
        timeout: float = 30.0,
        max_depth: int = 4,
        max_pages: int = 8000,
        obey_robots: bool = True,
        log: Callable[[str], None] = print,
        get: Callable[[str, float], tuple[int, str, str, list[str]]] = http_get,
    ) -> None:
        self.profile = profile
        self.out = Path(out_dir)
        self.html_dir = self.out / "html"
        self.pages_path = self.out / "pages.jsonl"
        self.workers, self.timeout = workers, timeout
        self.max_depth, self.max_pages = max_depth, max_pages
        self.log, self._get = log, get
        self.limiter = HostLimiter(delay_seconds / workers)
        self.robots = (
            Robots(lambda url: (lambda r: (r[0], r[2]))(self._get(url, timeout))) if obey_robots else None
        )
        self.html_dir.mkdir(parents=True, exist_ok=True)
        self.done: dict[str, dict[str, Any]] = {}
        if self.pages_path.exists():
            with self.pages_path.open(encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    self.done[row["url"]] = row
        self._lock = threading.Lock()

    # -- storage ---------------------------------------------------------------
    def html_path(self, url: str) -> Path:
        return self.html_dir / html_name(url)

    def read_html(self, url: str) -> str | None:
        path = self.html_path(url)
        if not path.exists():
            return None
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return fh.read()

    def _record(self, row: dict[str, Any]) -> None:
        with self._lock:
            self.done[row["url"]] = row
            with self.pages_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _settled(self, url: str) -> bool:
        return self.done.get(url, {}).get("status") in FINAL

    # -- one page --------------------------------------------------------------
    def fetch_one(self, url: str, depth: int) -> dict[str, Any]:
        language, region = self.profile.locale_of(url)
        row: dict[str, Any] = {
            "url": url, "lang": language, "region": region, "depth": depth,
            "fetched_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        }
        if self.robots is not None and not self.robots.allowed(url):
            return {**row, "status": "robots-disallowed"}
        self.limiter.wait(url)
        status, final, html, chain = self._get(url, self.timeout)
        row["http_status"] = status
        if status == 0:
            self.limiter.failure(url)
            return {**row, "status": "throttled", "error": "timeout / reset after retries"}
        self.limiter.success(url)
        if chain or (final and final.rstrip("/") != url.rstrip("/")):
            # Recorded, not extracted: the target is crawled in its own right when in scope.
            return {**row, "status": "redirect", "redirect_to": final}
        if status in (404, 410):
            return {**row, "status": "not-found"}
        if status != 200 or not html or looks_blocked(status, html):
            return {**row, "status": "error", "error": f"HTTP {status}"}
        moved = redirect_target(html, url)
        if moved and moved != url:
            return {**row, "status": "redirect", "redirect_to": moved}
        if not is_usable(html):
            # A JS application shell (check-in, flight status). Settled, never indexed.
            # Pages that only render in a browser need aco-sync's Playwright path.
            return {**row, "status": "shell", "error": "JS shell over HTTP"}
        with gzip.open(self.html_path(url), "wt", encoding="utf-8") as fh:
            fh.write(html)
        return {**row, "status": "ok", "bytes": len(html.encode("utf-8"))}

    # -- the crawl -------------------------------------------------------------
    def run(self, seeds: list[str] | None = None, *, limit: int | None = None) -> dict[str, int]:
        """Breadth-first from ``seeds`` (default: the profile's), bounded by depth and pages.

        A settled URL is not fetched again, but its saved HTML still feeds the
        frontier, so a resumed crawl keeps walking where it stopped.
        """
        frontier: deque[tuple[str, int]] = deque((u, 0) for u in (seeds or self.profile.seeds()))
        queued = {u for u, _ in frontier}
        budget = limit if limit is not None else self.max_pages
        fetched = 0
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            while frontier:
                batch: list[tuple[str, int]] = []
                while frontier and len(batch) < self.workers * 4:
                    batch.append(frontier.popleft())
                todo = []
                for url, depth in batch:
                    if self._settled(url):
                        self._expand(url, depth, frontier, queued)
                    elif fetched + len(todo) < budget:
                        todo.append((url, depth))
                for (url, depth), row in zip(todo, pool.map(lambda ud: self.fetch_one(*ud), todo)):
                    self._record(row)
                    fetched += 1
                    self.log(f"[{fetched}] {row['status']:<17} d{depth} {url}")
                    if row["status"] == "redirect":
                        target = self.profile.normalise(row.get("redirect_to", ""))
                        if self.profile.in_scope(target) and target not in queued:
                            queued.add(target)
                            frontier.append((target, depth))
                    elif row["status"] == "ok":
                        self._expand(url, depth, frontier, queued)
                if fetched >= budget:
                    break
        counts: dict[str, int] = {}
        for row in self.done.values():
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        return counts

    def _expand(self, url: str, depth: int, frontier: deque, queued: set[str]) -> None:
        if depth >= self.max_depth or self.done.get(url, {}).get("status") != "ok":
            return
        html = self.read_html(url)
        if not html:
            return
        for link in links_in(html, url, self.profile):
            if link not in queued:
                queued.add(link)
                frontier.append((link, depth + 1))

    def ok_pages(self) -> list[dict[str, Any]]:
        return sorted((r for r in self.done.values() if r.get("status") == "ok"), key=lambda r: r["url"])

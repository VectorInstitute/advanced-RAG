"""HTTP plumbing: browser-coherent headers, per-thread sessions, host throttling, robots.

aircanada.com runs Akamai Bot Manager. A bare client is refused; coherent browser
headers (a User-Agent whose sec-ch-ua and platform agree) are served real
server-rendered content. Ported from ``pipeline/fetch.py``, ``v3/discover.py`` and
``v3/robots.py``.
"""

from __future__ import annotations

import hashlib
import re
import threading
import time
from urllib.parse import urljoin, urlparse

_PROFILES = (
    {"ua": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"),
     "sec_ch_ua": '"Google Chrome";v="126", "Chromium";v="126", "Not.A/Brand";v="24"',
     "platform": '"macOS"', "mobile": "?0"},
    {"ua": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"),
     "sec_ch_ua": '"Google Chrome";v="125", "Chromium";v="125", "Not.A/Brand";v="24"',
     "platform": '"Windows"', "mobile": "?0"},
    {"ua": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 "
            "(KHTML, like Gecko) Version/17.4.1 Safari/605.1.15"),
     "sec_ch_ua": "", "platform": "", "mobile": ""},
)

_BLOCK_MARKERS = ("access denied", "reference #", "akamai error", "you have been blocked",
                  "request blocked", "bot detected", "/_sec/cp_challenge", "errors.edgesuite")


def browser_headers(url: str) -> dict[str, str]:
    """One internally consistent browser identity, chosen per URL so retries keep it."""
    profile = _PROFILES[int(hashlib.sha256(url.encode()).hexdigest(), 16) % len(_PROFILES)]
    headers = {
        "User-Agent": profile["ua"],
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-CA,en;q=0.9" if "/ca/" in url else "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Connection": "keep-alive",
    }
    if profile["sec_ch_ua"]:
        headers["sec-ch-ua"] = profile["sec_ch_ua"]
        headers["sec-ch-ua-mobile"] = profile["mobile"]
        headers["sec-ch-ua-platform"] = profile["platform"]
    return headers


_LOCAL = threading.local()


def session():
    """One ``requests.Session`` per thread; a shared one races its connection pool."""
    existing = getattr(_LOCAL, "session", None)
    if existing is None:
        import requests

        existing = _LOCAL.session = requests.Session()
    return existing


def looks_blocked(status: int, html: str) -> bool:
    """A bot-manager challenge, whatever status it arrived with."""
    if status in (401, 403, 405, 406, 429) or status >= 500:
        return True
    return any(marker in (html or "")[:4000].lower() for marker in _BLOCK_MARKERS)


_JS_REDIRECT = re.compile(r"""window\.location(?:\.href)?\s*=\s*["']([^"']+)["']""")


def redirect_target(html: str, base_url: str) -> str | None:
    """Destination of a retired page that answers 200 with only a JS redirect stub."""
    if not html or len(html) > 4000:
        return None
    match = _JS_REDIRECT.search(html)
    if not match:
        return None
    body = re.sub(r"<script.*?</script>|<style.*?</style>|<!--.*?-->", " ", html, flags=re.S | re.I)
    if len(re.sub(r"<[^>]+>|\s+", "", body)) > 40:
        return None
    return urljoin(base_url, match.group(1))


def http_get(url: str, timeout: float = 30.0) -> tuple[int, str, str, list[str]]:
    """``(status, final_url, text, redirect_chain)``. Status 0 means throttled.

    0 is "every attempt timed out, reset or got a retryable 429/5xx", retried
    later and never read as "the page does not exist".
    """
    import requests

    for attempt in range(3):
        try:
            response = session().get(url, headers=browser_headers(url), timeout=timeout,
                                     allow_redirects=True)
        except requests.RequestException:
            time.sleep(2.0 * (2 ** attempt))
            continue
        if response.status_code in (429, 500, 502, 503, 504):
            time.sleep(3.0 * (2 ** attempt))
            continue
        return response.status_code, response.url, response.text, [r.url for r in response.history]
    return 0, url, "", []


class HostLimiter:
    """At most one request start per ``interval`` seconds per host, slower while refused.

    Each consecutive failure doubles the host's interval (up to 16x); each
    success halves the extra back toward the configured politeness.
    """

    MAX_FACTOR = 16.0

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._next: dict[str, float] = {}
        self._factor: dict[str, float] = {}
        self._lock = threading.Lock()

    @staticmethod
    def _host(url: str) -> str:
        return urlparse(url).netloc or url

    def failure(self, url: str) -> None:
        host = self._host(url)
        with self._lock:
            self._factor[host] = min(self.MAX_FACTOR, self._factor.get(host, 1.0) * 2.0)

    def success(self, url: str) -> None:
        host = self._host(url)
        with self._lock:
            factor = 1.0 + (self._factor.get(host, 1.0) - 1.0) / 2.0
            self._factor[host] = 1.0 if factor < 1.05 else factor

    def wait(self, url: str) -> None:
        host = self._host(url)
        with self._lock:
            now = time.time()
            start = max(now, self._next.get(host, 0.0))
            self._next[host] = start + self._interval * self._factor.get(host, 1.0)
        if start > now:
            time.sleep(start - now)


# --- robots.txt, with the * and $ wildcards urllib.robotparser ignores ---------

def parse_robots(text: str, agent: str = "*") -> list[tuple[bool, str]]:
    groups: dict[str, list[tuple[bool, str]]] = {}
    current: list[str] = []
    reading_agents = False
    for raw in (text or "").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        key, value = (part.strip() for part in line.split(":", 1))
        key = key.lower()
        if key == "user-agent":
            if not reading_agents:
                current = []
            current.append(value.lower())
            groups.setdefault(value.lower(), [])
            reading_agents = True
        elif key in ("allow", "disallow"):
            reading_agents = False
            if value:
                for name in current:
                    groups.setdefault(name, []).append((key == "allow", value))
        else:
            reading_agents = False
    return groups.get(agent.lower()) or groups.get("*") or []


def _pattern(pattern: str) -> re.Pattern:
    anchored = pattern.endswith("$")
    body = re.escape(pattern[:-1] if anchored else pattern).replace(r"\*", ".*")
    return re.compile("^" + body + ("$" if anchored else ""))


def robots_allowed(rules: list[tuple[bool, str]], url: str) -> bool:
    """Longest matching rule wins; Allow wins a tie (RFC 9309 section 2.2.2)."""
    parts = urlparse(url)
    path = (parts.path or "/") + (("?" + parts.query) if parts.query else "")
    best: tuple[int, bool] | None = None
    for allow, pattern in rules:
        if _pattern(pattern).match(path):
            score = (len(pattern), allow)
            if best is None or score > best:
                best = score
    return True if best is None else best[1]


class Robots:
    """Per-host cache. A 4xx robots.txt allows all; 5xx/unreachable disallows all."""

    def __init__(self, fetch) -> None:
        self._fetch = fetch  # url -> (status, text)
        self._rules: dict[str, list[tuple[bool, str]] | None] = {}
        self._lock = threading.Lock()

    def allowed(self, url: str) -> bool:
        host = urlparse(url).netloc
        with self._lock:
            if host not in self._rules:
                status, text = self._fetch(f"https://{host}/robots.txt")
                if status == 200:
                    self._rules[host] = parse_robots(text)
                elif 400 <= status < 500:
                    self._rules[host] = []
                else:
                    self._rules[host] = None
            rules = self._rules[host]
        return False if rules is None else robots_allowed(rules, url)

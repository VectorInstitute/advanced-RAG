"""Offline tests: the HTTP layer is injected, so nothing touches aircanada.com."""

from __future__ import annotations

import json

from aco_crawler import Crawler, aco_profile, extract_page
from aco_crawler.http import parse_robots, redirect_target, robots_allowed
from aco_crawler.scope import SiteProfile

BASE = "https://www.aircanada.com"
PAGE = BASE + "/ca/en/aco/home/plan/baggage.html"
FR = BASE + "/ca/fr/aco/home/plan/baggage.html"


def _html(title: str, body: str, links: str = "") -> str:
    filler = "<p>" + "Checked baggage allowance applies to every fare. " * 30 + "</p>"
    return (f"<html><head><title>{title}</title></head><body><nav><a href='/x'>nav</a></nav>"
            f"<main><h1>{title}</h1>{body}{filler}{links}</main></body></html>")


def test_profile_requires_hosts():
    try:
        SiteProfile(name="x", base="https://a.test", hosts=())
    except ValueError:
        return
    raise AssertionError("a profile with no hosts must be refused")


def test_scope_rules():
    p = aco_profile()
    assert p.in_scope(PAGE) and p.in_scope(FR)
    assert not p.in_scope(BASE + "/us/en/aco/home/plan/baggage.html")  # other market
    assert not p.in_scope(BASE + "/ca/en/aco/home/plan/flights-to-rome.html")  # denied
    assert not p.in_scope(BASE + "/ca/en/aco/home/plan/baggage.pdf")  # suffix
    assert not p.in_scope("https://evil.test/ca/en/aco/home/plan/baggage.html")  # host
    assert p.normalise(PAGE + "?utm=1#top") == PAGE


def test_seeds_cross_locales():
    p = aco_profile()
    seeds = p.seeds()
    assert len(seeds) == len(p.seed_paths) * 2 and all(p.in_scope(s) for s in seeds)


def test_robots_wildcards_and_longest_match():
    rules = parse_robots("User-agent: *\nDisallow: /*search-results\nAllow: /a/b\nDisallow: /a\n")
    assert not robots_allowed(rules, BASE + "/x/search-results")
    assert robots_allowed(rules, BASE + "/a/b")
    assert not robots_allowed(rules, BASE + "/a/c")


def test_redirect_stub_only_when_nothing_else():
    stub = '<script>window.location.href = "/ca/en/new.html";</script>'
    assert redirect_target(stub, BASE + "/old.html") == BASE + "/ca/en/new.html"
    assert redirect_target(_html("t", "<p>real</p>"), BASE) is None


def test_extract_sections_in_order_and_drops_nav():
    html = _html("Baggage", "<p>Intro line.</p><h2>Fees</h2><ul><li>First bag $30</li></ul>")
    page = extract_page(html, PAGE)
    assert page["title"] == "Baggage"
    assert [s["heading"] for s in page["sections"]] == ["Baggage", "Fees"]
    assert "First bag $30" in page["sections"][1]["text"]
    assert "nav" not in page["text"].split()


def test_crawl_resumes_and_follows_links(tmp_path):
    pages = {
        PAGE: _html("Baggage", "<p>x</p>", f"<a href='{BASE}/ca/en/aco/home/plan/pets.html'>pets</a>"
                    f"<a href='https://other.test/a.html'>off</a>"),
        BASE + "/ca/en/aco/home/plan/pets.html": _html("Pets", "<p>y</p>"),
    }
    calls: list[str] = []

    def fake_get(url, timeout):
        calls.append(url)
        if url.endswith("robots.txt"):
            return 404, url, "", []
        return (200, url, pages[url], []) if url in pages else (404, url, "", [])

    def crawler():
        return Crawler(aco_profile(("ca/en",)), tmp_path, delay_seconds=0, log=lambda _: None, get=fake_get)

    first = crawler().run(seeds=[PAGE])
    assert first == {"ok": 2}
    fetched = [c for c in calls if not c.endswith("robots.txt")]
    assert fetched == [PAGE, BASE + "/ca/en/aco/home/plan/pets.html"]

    calls.clear()
    second = crawler().run(seeds=[PAGE])  # checkpoint: nothing fetched again
    assert second == {"ok": 2} and calls == []
    rows = [json.loads(line) for line in (tmp_path / "pages.jsonl").read_text("utf-8").splitlines()]
    assert len(rows) == 2


def test_shell_and_throttle_are_not_indexed(tmp_path):
    def fake_get(url, timeout):
        if url.endswith("robots.txt"):
            return 404, url, "", []
        if url == PAGE:
            return 200, url, "<html><body><main>Loading...</main></body></html>" + " " * 1300, []
        return 0, url, "", []

    c = Crawler(aco_profile(("ca/en",)), tmp_path, delay_seconds=0, log=lambda _: None, get=fake_get)
    c.run(seeds=[PAGE, BASE + "/ca/en/aco/home/plan/pets.html"])
    assert c.done[PAGE]["status"] == "shell"
    assert c.done[BASE + "/ca/en/aco/home/plan/pets.html"]["status"] == "throttled"
    assert c.ok_pages() == []


def test_shipped_test_data_loads():
    from aco_crawler import testdata as t

    assert len(t.load_non_negotiable_csv()) > 100
    seeds = t.load_non_negotiable_seeds()
    assert {s["language"] for s in seeds} == {"en", "fr"}
    cases = t.load_silver_cases()
    assert all(c["inputs"]["question"] and c["outputs"]["expected_urls"] for c in cases)
    pages = t.load_silver_pages()
    assert pages and all("_meta" not in p for p in pages)

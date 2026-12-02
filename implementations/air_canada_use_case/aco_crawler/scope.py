"""What the crawler may fetch. Ported from ``pipeline/profiles.py`` and ``in_scope_for``.

A profile fails closed: ``hosts`` has no default, so a profile that does not say
where it may go cannot be built.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import parse_qsl, urldefrag, urlencode, urlparse, urlunparse

_LOCALE_PATH2 = re.compile(r"/([a-z]{2})/([a-z]{2})/", re.I)


@dataclass(frozen=True)
class SiteProfile:
    """Where a crawl may go. ``hosts`` and ``base`` are required on purpose."""

    name: str
    base: str
    hosts: tuple[str, ...]
    seed_paths: tuple[str, ...] = ()
    #: ``region/language`` pairs to keep, e.g. ``("ca/en", "ca/fr")``.
    locales: tuple[str, ...] = ("ca/en", "ca/fr")
    allow_path_prefixes: tuple[str, ...] = ()
    deny_path_substrings: tuple[str, ...] = ()
    require_suffix: str | None = ".html"
    preserve_query: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.hosts or not self.base:
            raise ValueError(
                f"site profile {self.name!r} needs hosts and base; a profile that does "
                "not say where it may go is a crawler pointed at the open internet"
            )

    def locale_of(self, url: str) -> tuple[str, str]:
        """(language, region) the URL declares, either possibly empty."""
        found = _LOCALE_PATH2.search(urlparse(url).path or "")
        return (found.group(2).lower(), found.group(1).lower()) if found else ("", "")

    def normalise(self, url: str) -> str:
        """One spelling per page: fragment dropped, only whitelisted query kept."""
        url, _ = urldefrag(url or "")
        parts = urlparse(url)
        wanted = {p.lower() for p in self.preserve_query}
        keep = sorted((k, v) for k, v in parse_qsl(parts.query) if k.lower() in wanted)
        return urlunparse(parts._replace(query=urlencode(keep), fragment=""))

    def in_scope(self, url: str) -> bool:
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or parts.netloc not in self.hosts:
            return False
        path = parts.path
        if self.require_suffix and not path.endswith(self.require_suffix):
            return False
        if any(bad in path for bad in self.deny_path_substrings):
            return False
        if self.allow_path_prefixes and not any(p in path for p in self.allow_path_prefixes):
            return False
        if self.locales:
            language, region = self.locale_of(url)
            if f"{region}/{language}" not in {loc.lower() for loc in self.locales}:
                return False
        return True

    def seeds(self) -> list[str]:
        """Seed paths crossed with locales, so a hub is crawled in every language."""
        base = self.base.rstrip("/")
        return [f"{base}/{loc}{path}" for loc in self.locales for path in self.seed_paths]


def aco_profile(locales: tuple[str, ...] = ("ca/en", "ca/fr")) -> SiteProfile:
    """The ACO help tree, with the same seeds and scope as aco-sync/config.yaml."""
    return SiteProfile(
        name="aco",
        base="https://www.aircanada.com",
        hosts=("www.aircanada.com", "aircanada.com"),
        locales=locales,
        seed_paths=(
            "/aco/home/fly/customer-support/frequently-asked-questions.html",
            "/aco/home/fly/customer-support.html",
            "/aco/home/plan/baggage.html",
            "/aco/home/plan/special-assistance.html",
            "/aco/home/plan/special-assistance/pets.html",
            "/aco/home/plan/medical-mobility.html",
            "/aco/home/fly/check-in.html",
            "/aco/home/fly/at-the-airport.html",
            "/aco/home/fly/onboard.html",
            "/aco/home/fly/onboard/fleet.html",
            "/aco/home/book/travel-news-and-updates.html",
            "/aco/home/aeroplan.html",
            "/aco/home/legal/products-and-services.html",
        ),
        allow_path_prefixes=(
            "/aco/home/fly/",
            "/aco/home/plan/",
            "/aco/home/book/",
            "/aco/home/aeroplan/",
            "/aco/home/aeroplan.html",
            "/aco/home/about/",
            "/aco/home/legal/",
            "/customer-profile/",
        ),
        deny_path_substrings=(
            "/flights-to-",
            "/flights-from-",
            "news-archive",
            "/book/special-offers",
            "/aeroplan/promotions",
            "/routes-and-partners/where-we-fly",
        ),
    )

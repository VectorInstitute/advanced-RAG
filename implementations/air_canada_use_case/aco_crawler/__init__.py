"""Polite link crawler for the Air Canada ACO help tree (www.aircanada.com).

Ported from ``aco-sync/v3`` in ac-cct-bravo-platform, trimmed to what the RAG
training needs: discover pages, save their HTML, and extract clean text. It has
no database, no embedding and no browser dependency.
"""

from .crawl import Crawler
from .extract import extract_page
from .scope import SiteProfile, aco_profile

__all__ = ["Crawler", "SiteProfile", "aco_profile", "extract_page"]

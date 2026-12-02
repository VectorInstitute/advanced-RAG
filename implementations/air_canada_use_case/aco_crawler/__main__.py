"""``python -m aco_crawler crawl|extract`` (run from implementations/air_canada_use_case)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .crawl import Crawler
from .extract import extract_page
from .scope import aco_profile

DEFAULT_OUT = Path("data/aco")


def _crawl(args: argparse.Namespace) -> int:
    profile = aco_profile(tuple(args.locales))
    crawler = Crawler(profile, args.out, workers=args.workers, delay_seconds=args.delay,
                      max_depth=args.max_depth, max_pages=args.max_pages,
                      obey_robots=not args.ignore_robots)
    counts = crawler.run(limit=args.limit)
    print("done:", json.dumps(counts, sort_keys=True))
    return 0


def export_text(out_dir: Path | str, *, min_chars: int = 200) -> tuple[Path, int, int]:
    """Write ``pages_text.jsonl`` from the saved HTML. Returns ``(path, kept, skipped)``."""
    crawler = Crawler(aco_profile(), out_dir, obey_robots=False)
    target = Path(out_dir) / "pages_text.jsonl"
    kept = skipped = 0
    with target.open("w", encoding="utf-8") as fh:
        for row in crawler.ok_pages():
            html = crawler.read_html(row["url"])
            page = extract_page(html or "", row["url"]) if html else None
            if not page or len(page["text"]) < min_chars:
                skipped += 1
                continue
            page.update(lang=row.get("lang"), region=row.get("region"), fetched_at=row["fetched_at"])
            fh.write(json.dumps(page, ensure_ascii=False) + "\n")
            kept += 1
    return target, kept, skipped


def _extract(args: argparse.Namespace) -> int:
    target, kept, skipped = export_text(args.out, min_chars=args.min_chars)
    print(f"wrote {kept} pages to {target} ({skipped} skipped as too short)")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="aco_crawler", description=__doc__)
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="output directory (default: data/aco)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    crawl = sub.add_parser("crawl", help="fetch pages and save their HTML (resumable)")
    crawl.add_argument("--limit", type=int, help="fetch at most N new pages (use while trying things)")
    crawl.add_argument("--locales", nargs="+", default=["ca/en", "ca/fr"])
    crawl.add_argument("--workers", type=int, default=2)
    crawl.add_argument("--delay", type=float, default=2.5, help="seconds per request per host, shared")
    crawl.add_argument("--max-depth", type=int, default=4)
    crawl.add_argument("--max-pages", type=int, default=8000)
    crawl.add_argument("--ignore-robots", action="store_true")
    crawl.set_defaults(func=_crawl)

    extract = sub.add_parser("extract", help="write pages_text.jsonl from the saved HTML")
    extract.add_argument("--min-chars", type=int, default=200)
    extract.set_defaults(func=_extract)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

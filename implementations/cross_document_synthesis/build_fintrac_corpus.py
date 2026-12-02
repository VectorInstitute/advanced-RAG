#!/usr/bin/env python3
"""Fetch FINTRAC strategic intelligence into the local cache and check the questions.

The pages are Crown copyright, reusable for non-commercial purposes with
attribution; commercial redistribution needs permission. The snapshot (article
text) is written to the local corpus cache only. ``fintrac/manifest.json``
(metadata and per-document digests, no text) and ``fintrac/questions.json`` are
the committed pieces.

Examples
--------
First build, or after FINTRAC publishes or edits a page, from the repository root::

    $ export PYTHONPATH=aieng-advanced-rag
    $ python implementations/cross_document_synthesis/build_fintrac_corpus.py --pin

Later builds verify the fetched text against the committed manifest::

    $ python implementations/cross_document_synthesis/build_fintrac_corpus.py

``--offline`` re-checks an existing snapshot without network access.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from aieng.advanced_rag.corpora import fintrac


HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "fintrac" / "manifest.json"
QUESTIONS = HERE / "fintrac" / "questions.json"


def main() -> int:
    """Build or re-check the snapshot, optionally re-pin, and resolve questions."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pin", action="store_true", help="Write fintrac/manifest.json from this snapshot")
    parser.add_argument("--offline", action="store_true", help="Re-check the cached snapshot without fetching")
    parser.add_argument("--allow-drift", action="store_true", help="Report, rather than refuse, changed pages")
    parser.add_argument("--snapshot", type=Path, help="Snapshot path (default: the shared corpus cache)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between page requests")
    args = parser.parse_args()

    path = args.snapshot or fintrac.snapshot_path()
    if args.offline:
        snapshot = fintrac.read_snapshot(path)
    else:
        snapshot = fintrac.build_snapshot(delay_seconds=args.delay)
        fintrac.write_snapshot(snapshot, path)
        print(f"Wrote {len(snapshot.passages)} passages from {len(snapshot.publications)} publications to {path}")

    if args.pin:
        MANIFEST.write_text(json.dumps(fintrac.manifest_from(snapshot), ensure_ascii=False, indent=1) + "\n")
        print(f"Pinned {MANIFEST.relative_to(HERE.parents[1])}; commit it with any question changes.")
    elif MANIFEST.exists():
        drift = fintrac.check_against_manifest(snapshot, json.loads(MANIFEST.read_text()), allow_drift=args.allow_drift)
        print("Matches the pinned manifest." if not drift else f"Changed since pinning: {', '.join(drift)}")
    else:
        print("No manifest yet: rerun with --pin to create fintrac/manifest.json.")

    questions = fintrac.load_questions(QUESTIONS, snapshot.passages)
    known = {p.slug for p in snapshot.publications}
    unknown = sorted({d for q in questions for d in q.documents} - known)
    if unknown:
        print(f"Questions cite publications no longer in the index: {', '.join(unknown)}", file=sys.stderr)
        return 1
    counts = Counter((q.split, q.category) for q in questions)
    print("Questions resolved:", ", ".join(f"{s}/{c}={n}" for (s, c), n in sorted(counts.items())))
    multi = [
        q.question_id
        for q in questions
        if q.category in ("cross-doc", "aggregation") and len(set(q.documents)) > 1 and len(q.supporting_ids) < 2
    ]
    if multi:
        print(f"Multi-publication questions resolving to one passage: {', '.join(multi)}", file=sys.stderr)
        return 1
    problems = fintrac.audit_answers(QUESTIONS, snapshot)
    if problems:
        print("Answer audit failed:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 1
    print("Answer audit passed: every span and item answer is backed by its evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

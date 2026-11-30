"""Download posted study PDFs from a saved ClinicalTrials.gov study export."""

import argparse
import time
from pathlib import Path

import requests

if __package__:
    from .study_documents import create_session, download_documents, extract_documents, load_studies
    from .study_paths import DOCUMENTS_DIR, STUDIES_JSON
else:
    from study_documents import create_session, download_documents, extract_documents, load_studies
    from study_paths import DOCUMENTS_DIR, STUDIES_JSON


def download_study_pdfs(studies, output_dir, session, delay=0.5, dry_run=False):
    downloaded = skipped = planned = errors = 0
    for nct_id, study in studies.items():
        try:
            documents = extract_documents(nct_id, study)
        except (ValueError, TypeError, AttributeError) as error:
            print(f"Error reading documents for {nct_id}: {error}")
            errors += 1
            continue
        for document in documents:
            if not document["filename"].lower().endswith(".pdf"):
                continue
            inventory = {"documents": [document]}
            item = download_documents(inventory, output_dir, protocols_only=False)[0]
            if item["path"].exists():
                print(f"Skipped existing: {item['path']}")
                skipped += 1
                continue
            if dry_run:
                print(f"Would download: {item['url']} -> {item['path']}")
                planned += 1
                continue
            if downloaded + errors:
                time.sleep(delay)
            try:
                download_documents(inventory, output_dir, protocols_only=False, execute=True, session=session)
                print(f"Downloaded: {item['path']}")
                downloaded += 1
            except (requests.RequestException, OSError) as error:
                print(f"Error downloading {item['url']}: {error}")
                errors += 1
    print(f"Downloaded: {downloaded}; skipped: {skipped}; planned: {planned}; errors: {errors}.")
    return 1 if errors else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=STUDIES_JSON, help="Saved study JSON array")
    parser.add_argument("--output-dir", type=Path, default=DOCUMENTS_DIR,
                        help="Output directory; PDFs are saved under files/NCT_ID/")
    parser.add_argument("--nct-id", action="append", help="Restrict to an NCT ID; repeat to select more")
    parser.add_argument("--delay", type=float, default=0.5, help="Seconds between download requests")
    parser.add_argument("--dry-run", action="store_true", help="List downloads without requesting PDFs")
    args = parser.parse_args(argv)
    if args.delay < 0:
        parser.error("--delay must be nonnegative")
    try:
        studies = load_studies(args.input)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        parser.exit(1, f"Could not load study JSON: {error}\n")
    if args.nct_id:
        requested = list(dict.fromkeys(args.nct_id))
        if any(nct_id not in studies for nct_id in requested):
            parser.error("Every --nct-id must exist in the input study export")
        studies = {nct_id: studies[nct_id] for nct_id in requested}
    with create_session() as session:
        return download_study_pdfs(studies, args.output_dir, session, args.delay, args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
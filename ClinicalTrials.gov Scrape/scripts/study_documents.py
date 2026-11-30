"""Inventory posted study documents without downloading their contents."""

import argparse
import csv
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

if __package__:
    from .study_paths import DOCUMENTS_DIR, STUDIES_JSON
else:
    from study_paths import DOCUMENTS_DIR, STUDIES_JSON


STUDIES_ENDPOINT = "https://clinicaltrials.gov/api/v2/studies"
CDN_BASE_URL = "https://cdn.clinicaltrials.gov/large-docs"
DOCUMENT_FIELDS = [
    "NCT_ID", "filename", "typeAbbrev", "label", "hasProtocol", "hasSap",
    "hasIcf", "date", "uploadDate", "size", "url", "download_path",
]
STUDY_FIELDS = ["NCT_ID", "status", "document_count", "has_protocol", "error"]


def validate_nct_id(nct_id):
    if not isinstance(nct_id, str) or not re.fullmatch(r"NCT[0-9]{8}", nct_id):
        raise ValueError(f"Invalid NCT ID: {nct_id!r}")
    return nct_id


def document_record(nct_id, document):
    validate_nct_id(nct_id)
    filename = document.get("filename")
    if (not isinstance(filename, str) or not filename
            or any(character in filename for character in '/\\:<>"|?*')
            or filename in (".", "..") or filename.endswith((".", " "))):
        raise ValueError(f"Missing or unsafe document filename for {nct_id}: {filename!r}")
    record = dict(document)
    record.update({
        "NCT_ID": nct_id,
        "url": f"{CDN_BASE_URL}/{nct_id[-2:]}/{nct_id}/{quote(filename, safe='')}",
        "download_path": f"files/{nct_id}/{filename}",
    })
    if "hasProtocol" not in record:
        record["hasProtocol"] = "Prot" in document.get("typeAbbrev", "").split("_")
    return record


def add_document_urls(study):
    nct_id = study.get("protocolSection", {}).get("identificationModule", {}).get("nctId")
    section = study.get("documentSection", {})
    module = section.get("largeDocumentModule", {}) if isinstance(section, dict) else None
    documents = module.get("largeDocs", []) if isinstance(module, dict) else None
    if not isinstance(documents, list):
        print(f"Warning: invalid document list for {nct_id}")
        return []
    urls = []
    for document in documents:
        try:
            url = document_record(nct_id, document)["url"]
            document["url"] = url
            urls.append(url)
        except (ValueError, TypeError, AttributeError) as error:
            print(f"Warning: could not construct document URL: {error}")
    return urls


def extract_documents(nct_id, study):
    if not isinstance(study, dict):
        raise ValueError("API response must be a JSON object")
    documents = study.get("documentSection", {}).get("largeDocumentModule", {}).get("largeDocs", [])
    if not isinstance(documents, list):
        raise ValueError("largeDocs must be a list")
    return [document_record(nct_id, document) for document in documents]


def load_studies(path):
    with Path(path).open(encoding="utf-8") as file:
        studies = json.load(file)
    if not isinstance(studies, list):
        raise ValueError("Input must be the complete study JSON array")
    indexed = {}
    for study in studies:
        nct_id = validate_nct_id(study.get("protocolSection", {}).get("identificationModule", {}).get("nctId"))
        indexed[nct_id] = study
    return indexed


def create_session():
    session = requests.Session()
    retry = Retry(total=3, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
                  allowed_methods=["GET"], respect_retry_after_header=True)
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def build_inventory(studies, session, source="api", delay=0.5):
    inventory = {"generated_at": datetime.now(timezone.utc).isoformat(),
                 "source": source, "studies": [], "documents": []}
    for index, (nct_id, saved_study) in enumerate(studies.items()):
        validate_nct_id(nct_id)
        row = {"NCT_ID": nct_id, "status": "error", "document_count": None,
               "has_protocol": None, "error": ""}
        try:
            if source == "api":
                if index:
                    time.sleep(delay)
                response = session.get(f"{STUDIES_ENDPOINT}/{nct_id}",
                                       params={"format": "json", "fields": "DocumentSection"}, timeout=30)
                response.raise_for_status()
                study = response.json()
            else:
                study = saved_study
            documents = extract_documents(nct_id, study)
            row.update(status="available" if documents else "no_documents",
                       document_count=len(documents),
                       has_protocol=any(document.get("hasProtocol") is True for document in documents))
            inventory["documents"].extend(documents)
        except (requests.exceptions.RequestException, ValueError, TypeError, AttributeError) as error:
            row["error"] = str(error)
        inventory["studies"].append(row)
        print(f"[{index + 1}/{len(studies)}] {nct_id}: {row['status']} ({row['document_count']})")
    return inventory


def save_inventory(inventory, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "document_inventory.json").open("w", encoding="utf-8") as file:
        json.dump(inventory, file, indent=2, ensure_ascii=False)
    for filename, rows, fields in (
        ("available_documents.csv", inventory["documents"], DOCUMENT_FIELDS),
        ("study_document_status.csv", inventory["studies"], STUDY_FIELDS),
    ):
        with (output_dir / filename).open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                safe_row = {key: ("'" + value if isinstance(value, str)
                                  and value.startswith(("=", "+", "-", "@")) else value)
                            for key, value in row.items()}
                writer.writerow(safe_row)


def download_documents(inventory, output_dir=DOCUMENTS_DIR, protocols_only=True, execute=False, session=None):
    """Plan downloads by default; callers must explicitly opt in to file requests."""
    plan = []
    for document in inventory["documents"]:
        if protocols_only and document.get("hasProtocol") is not True:
            continue
        record = document_record(document["NCT_ID"], document)
        plan.append({"url": record["url"], "path": Path(output_dir) / record["download_path"]})
    if not execute:
        return plan
    own_session = session is None
    session = session if session is not None else create_session()
    try:
        for item in plan:
            target = item["path"]
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(target.name + ".part")
            try:
                with session.get(item["url"], stream=True, timeout=60) as response:
                    response.raise_for_status()
                    with partial.open("wb") as file:
                        for chunk in response.iter_content(chunk_size=65536):
                            if chunk:
                                file.write(chunk)
                partial.replace(target)
            finally:
                if partial.exists():
                    partial.unlink()
    finally:
        if own_session:
            session.close()
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=STUDIES_JSON)
    parser.add_argument("--output-dir", type=Path, default=DOCUMENTS_DIR)
    parser.add_argument("--source", choices=("api", "saved"), default="api",
                        help="Refresh document metadata from the API, or inventory saved study records offline")
    parser.add_argument("--nct-id", action="append", help="Restrict to an NCT ID; repeat to select more")
    parser.add_argument("--delay", type=float, default=0.5)
    args = parser.parse_args()
    if args.delay < 0:
        parser.error("--delay must be nonnegative")
    studies = load_studies(args.input)
    if args.nct_id:
        requested = list(dict.fromkeys(args.nct_id))
        if any(nct_id not in studies for nct_id in requested):
            parser.error("Every --nct-id must exist in the input study export")
        studies = {nct_id: studies[nct_id] for nct_id in requested}
    with create_session() as session:
        inventory = build_inventory(studies, session, args.source, args.delay)
    save_inventory(inventory, args.output_dir)
    errors = sum(row["status"] == "error" for row in inventory["studies"])
    protocols = sum(document.get("hasProtocol") is True for document in inventory["documents"])
    print(f"Listed {len(inventory['documents'])} documents ({protocols} containing protocols); {errors} errors.")
    print(f"Inventory: {args.output_dir}. No document files were downloaded.")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
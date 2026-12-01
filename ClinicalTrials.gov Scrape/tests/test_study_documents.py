import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import requests

from scripts.study_documents import (
    build_inventory, document_record, download_documents, extract_documents,
    load_studies, save_inventory,
)
from scripts.download_study_pdfs import download_study_pdfs, main as download_main


class StudyDocumentTests(unittest.TestCase):
    def study(self):
        return {"documentSection": {"largeDocumentModule": {"largeDocs": [
            {"filename": "Prot_SAP_000.pdf", "typeAbbrev": "Prot_SAP", "hasProtocol": True,
             "hasSap": True, "label": "Study Protocol and SAP"},
            {"filename": "ICF_001.pdf", "hasProtocol": False, "hasIcf": True},
        ]}}}

    def test_exact_filename_url_and_combined_protocol(self):
        documents = extract_documents("NCT12345607", self.study())
        self.assertEqual(documents[0]["url"],
                         "https://cdn.clinicaltrials.gov/large-docs/07/NCT12345607/Prot_SAP_000.pdf")
        self.assertEqual(documents[0]["download_path"], "files/NCT12345607/Prot_SAP_000.pdf")
        self.assertTrue(documents[0]["hasProtocol"])
        self.assertTrue(document_record("NCT12345607", {"filename": "Prot_000.pdf", "typeAbbrev": "Prot"})["hasProtocol"])

    def test_inventory_only_requests_api_and_distinguishes_errors(self):
        session = Mock()
        populated, empty, failed = Mock(), Mock(), Mock()
        populated.json.return_value = self.study()
        empty.json.return_value = {}
        failed.raise_for_status.side_effect = requests.HTTPError("404 not found")
        session.get.side_effect = [populated, empty, failed]
        with patch("scripts.study_documents.time.sleep"), patch("builtins.print"):
            inventory = build_inventory(dict.fromkeys(["NCT12345607", "NCT12345608", "NCT12345609"], {}), session)
        self.assertEqual([row["status"] for row in inventory["studies"]], ["available", "no_documents", "error"])
        self.assertEqual(inventory["studies"][1]["document_count"], 0)
        self.assertIsNone(inventory["studies"][2]["document_count"])
        self.assertEqual(len(inventory["documents"]), 2)
        for call in session.get.call_args_list:
            self.assertTrue(call.args[0].startswith("https://clinicaltrials.gov/api/v2/studies/NCT"))
            self.assertEqual(call.kwargs["params"]["fields"], "DocumentSection")

    def test_absent_and_malformed_documents(self):
        self.assertEqual(extract_documents("NCT12345607", {}), [])
        for study in ([], {"documentSection": {"largeDocumentModule": {"largeDocs": {}}}}):
            with self.assertRaises(ValueError):
                extract_documents("NCT12345607", study)
        for filename in (None, "../Prot.pdf", "nested/file.pdf", "bad\\file.pdf", "bad:stream.pdf"):
            with self.assertRaises(ValueError):
                document_record("NCT12345607", {"filename": filename})
        with self.assertRaises(ValueError):
            document_record("not-an-nct", {"filename": "Prot.pdf"})

    def test_saved_inventory_exports_and_download_plan_do_not_get_files(self):
        session = Mock()
        with patch("builtins.print"):
            inventory = build_inventory({"NCT12345607": self.study()}, session, source="saved")
        with tempfile.TemporaryDirectory() as directory:
            save_inventory(inventory, directory)
            with (Path(directory) / "available_documents.csv").open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["filename"], "Prot_SAP_000.pdf")
            self.assertEqual(json.loads((Path(directory) / "document_inventory.json").read_text(encoding="utf-8")), inventory)
            plan = download_documents(inventory, directory, session=session)
            self.assertEqual(len(plan), 1)
            self.assertEqual(len(download_documents(inventory, directory, protocols_only=False)), 2)
            self.assertFalse((Path(directory) / "files").exists())
        session.get.assert_not_called()

    def test_explicit_download_streams_to_nct_folder_and_skips_existing(self):
        inventory = {"documents": extract_documents("NCT12345607", self.study())}
        session = Mock()
        response = Mock()
        response.iter_content.return_value = [b"%PDF-", b"test"]
        session.get.return_value.__enter__ = Mock(return_value=response)
        session.get.return_value.__exit__ = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as directory:
            plan = download_documents(inventory, directory, execute=True, session=session)
            self.assertEqual(plan[0]["path"].read_bytes(), b"%PDF-test")
            download_documents(inventory, directory, execute=True, session=session)
            session.get.assert_called_once()

    def test_load_studies_deduplicates_ids(self):
        study = {"protocolSection": {"identificationModule": {"nctId": "NCT12345607"}}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "studies.json"
            path.write_text(json.dumps([study, study]), encoding="utf-8")
            self.assertEqual(load_studies(path), {"NCT12345607": study})

    def test_pdf_downloader_reads_saved_studies_and_skips_existing(self):
        study = self.study()
        study["protocolSection"] = {"identificationModule": {"nctId": "NCT12345607"}}
        study["documentSection"]["largeDocumentModule"]["largeDocs"].append({"filename": "notes.txt"})
        session = Mock()
        response = Mock()
        response.iter_content.return_value = [b"%PDF-test"]
        session.get.return_value.__enter__ = Mock(return_value=response)
        session.get.return_value.__exit__ = Mock(return_value=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "studies.json"
            path.write_text(json.dumps([study]), encoding="utf-8")
            with patch("scripts.download_study_pdfs.create_session") as create, patch("builtins.print"):
                create.return_value.__enter__.return_value = session
                self.assertEqual(download_main(["--input", str(path), "--output-dir", directory, "--delay", "0"]), 0)
                self.assertEqual(download_main(["--input", str(path), "--output-dir", directory, "--delay", "0"]), 0)
            self.assertEqual((Path(directory) / "files/NCT12345607/Prot_SAP_000.pdf").read_bytes(), b"%PDF-test")
            self.assertEqual((Path(directory) / "files/NCT12345607/ICF_001.pdf").read_bytes(), b"%PDF-test")
            self.assertEqual(session.get.call_count, 2)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), [study])

    def test_pdf_downloader_dry_run_and_continues_after_failure(self):
        session = Mock()
        studies = {"NCT12345607": self.study()}
        with tempfile.TemporaryDirectory() as directory, patch("builtins.print"):
            self.assertEqual(download_study_pdfs(studies, directory, session, dry_run=True), 0)
            session.get.assert_not_called()
            response = Mock()
            response.__enter__ = Mock(return_value=response)
            response.__exit__ = Mock(return_value=False)
            response.iter_content.return_value = [b"%PDF-test"]
            session.get.side_effect = [requests.HTTPError("failed"), response]
            self.assertEqual(download_study_pdfs(studies, directory, session, delay=0), 1)
            self.assertEqual(session.get.call_count, 2)
            self.assertTrue((Path(directory) / "files/NCT12345607/ICF_001.pdf").exists())


if __name__ == "__main__":
    unittest.main()
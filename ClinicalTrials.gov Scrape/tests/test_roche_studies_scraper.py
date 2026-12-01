import csv
import json
import tempfile
import unittest
from unittest.mock import patch

from scripts.roche_studies_scraper import RocheStudiesScraper
from scripts.rag_prepare import RocheStudiesRAGPreparer
from scripts.analyze_studies import RocheStudiesAnalyzer


class StudyExportTests(unittest.TestCase):
    def test_scrape_adds_document_urls_to_json_and_jsonl(self):
        study = {
            "protocolSection": {"identificationModule": {"nctId": "NCT00001021"}},
            "documentSection": {"largeDocumentModule": {"largeDocs": [
                {"filename": "Prot_000.pdf", "label": "Protocol"},
                {"filename": "SAP final.pdf"},
            ]}},
        }
        with tempfile.TemporaryDirectory() as output_dir:
            scraper = RocheStudiesScraper(output_dir)
            with patch.object(scraper, "fetch_studies_page", return_value={"studies": [study]}):
                scraper.scrape_all_studies()
            documents = study["documentSection"]["largeDocumentModule"]["largeDocs"]
            self.assertEqual(documents[0]["url"],
                             "https://cdn.clinicaltrials.gov/large-docs/21/NCT00001021/Prot_000.pdf")
            self.assertEqual(documents[1]["url"],
                             "https://cdn.clinicaltrials.gov/large-docs/21/NCT00001021/SAP%20final.pdf")
            self.assertEqual(documents[0]["filename"], "Prot_000.pdf")
            self.assertEqual(json.loads(scraper.save_to_json().read_text(encoding="utf-8")), [study])
            self.assertEqual(json.loads(scraper.save_to_jsonl().read_text(encoding="utf-8"))["study"], study)

    def test_rag_includes_urls_from_older_saved_records(self):
        study = {
            "protocolSection": {"identificationModule": {"nctId": "NCT00001021"}},
            "documentSection": {"largeDocumentModule": {"largeDocs": [
                {"filename": "Prot_000.pdf"}, {"filename": "../invalid.pdf"},
            ]}},
        }
        with tempfile.TemporaryDirectory() as output_dir:
            scraper = RocheStudiesScraper(output_dir)
            scraper.all_studies = [study, {"protocolSection": {"identificationModule": {"nctId": "NCT00001022"}}}]
            preparer = RocheStudiesRAGPreparer(str(scraper.save_to_json()))
            with patch("builtins.print"):
                documents = preparer.create_rag_documents()
            url = "https://cdn.clinicaltrials.gov/large-docs/21/NCT00001021/Prot_000.pdf"
            self.assertEqual(documents[0]["metadata"]["document_urls"], [url])
            self.assertIn(f"Study Document: {url}", documents[0]["content"])
            self.assertEqual(documents[1]["metadata"]["document_urls"], [])
            with patch("builtins.print"):
                self.assertEqual(scraper.extract_study_details(study)["Document_URLs"], [url])
                analyzer = RocheStudiesAnalyzer(str(scraper.output_dir / "roche_studies.json"))
                self.assertEqual(analyzer.get_study_summary(analyzer.studies[0])["Document_URLs"], [url])

    def test_csv_is_readable_and_jsonl_preserves_full_studies(self):
        criteria = 'Inclusion criteria:\n* Age 18 or older, with consent.\n\nExclusion criteria:\n* "Prior treatment".'
        study = {
            "protocolSection": {
                "identificationModule": {
                    "nctId": "NCT00000001",
                    "briefTitle": 'Title, "quoted"\nsecond line',
                    "officialTitle": "@formula-like text",
                },
                "statusModule": {
                    "startDateStruct": {"date": "2024-01"},
                    "primaryCompletionDateStruct": {"date": "2025-02-13", "type": "ESTIMATED"},
                    "whyStopped": "Enrollment ended",
                },
                "sponsorCollaboratorsModule": {"leadSponsor": {"name": "Example", "class": "INDUSTRY"}},
                "oversightModule": {"isFdaRegulatedDrug": True, "isFdaRegulatedDevice": False},
                "conditionsModule": {
                    "conditions": ["Disease A", "Disease B"],
                    "keywords": ["Keyword A", "Keyword B"],
                },
                "armsInterventionsModule": {"interventions": [
                    {"name": "Example Drug", "description": "10 mg"}
                ]},
                "designModule": {"enrollmentInfo": {"count": 42, "type": "ACTUAL"}},
                "eligibilityModule": {
                    "eligibilityCriteria": criteria,
                    "healthyVolunteers": False,
                    "sex": "ALL",
                    "genderBased": False,
                    "genderDescription": "Reported description",
                    "minimumAge": "18 Years",
                    "maximumAge": "75 Years",
                    "stdAges": ["ADULT", "OLDER_ADULT"],
                    "studyPopulation": "Adults,\nwith confirmed diagnosis",
                    "samplingMethod": "NON_PROBABILITY_SAMPLE",
                },
                "outcomesModule": {
                    "primaryOutcomes": [{"measure": str(i)} for i in range(3)],
                },
                "contactsLocationsModule": {
                    "centralContacts": [
                        {"name": "Example Contact", "phone": "555-0100", "email": "trial@example.org"}
                    ],
                    "locations": [
                        {"country": "Canada", "status": "RECRUITING"},
                        {"country": "United States", "status": "COMPLETED"},
                        {"country": "Canada", "status": "RECRUITING"},
                        {"facility": "Example Facility"},
                    ],
                },
            },
            "hasResults": False,
        }
        later_study = {
            "protocolSection": {"identificationModule": {
                "nctId": "NCT00000002",
                "officialTitle": "\U0001f600" * 16384,
            }},
            "hasResults": True,
            "resultsSection": {"outcomeMeasuresModule": {"outcomeMeasures": [{"title": "caf\u00e9"}]}},
            "documentSection": {"largeDocumentModule": {"largeDocs": [{"filename": "test.pdf"}]}},
            "derivedSection": {"conditionBrowseModule": {}},
            "futureField": {"absentOnFirst": None, "empty": [], "text": ""},
        }
        with tempfile.TemporaryDirectory() as output_dir:
            scraper = RocheStudiesScraper(output_dir)
            scraper.all_studies = [study, later_study]
            with patch("builtins.print") as output:
                csv_path = scraper.save_to_csv()
            warnings = [call.args[0] for call in output.call_args_list if call.args[0].startswith("Warning:")]
            self.assertEqual(len(warnings), 2)
            for warning, module in zip(warnings, ("eligibilityModule", "conditionsModule")):
                self.assertIn("NCT00000002", warning)
                self.assertIn(module, warning)
            assert csv_path is not None
            with csv_path.open(newline="", encoding="utf-8-sig") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual([row["NCT_ID"] for row in rows], ["NCT00000001", "NCT00000002"])
            self.assertFalse(any(key.startswith("api.") for key in rows[0]))
            self.assertTrue(all(len(cell.encode("utf-16-le")) // 2 <= 32767 for row in rows for cell in row.values()))
            self.assertEqual(rows[0]["Brief_Title"], 'Title, "quoted" second line')
            self.assertEqual(rows[0]["Official_Title"], "'@formula-like text")
            self.assertIn("See full record", rows[1]["Official_Title"])
            self.assertEqual(rows[0]["Start_Date"], "2024-01")
            self.assertEqual(rows[0]["Primary_Completion_Date"], "2025-02-13")
            self.assertEqual(rows[0]["Primary_Completion_Date_Type"], "ESTIMATED")
            self.assertEqual(rows[0]["Why_Stopped"], "Enrollment ended")
            self.assertEqual(rows[0]["Lead_Sponsor_Class"], "INDUSTRY")
            self.assertEqual(rows[0]["FDA_Regulated_Drug"], "True")
            self.assertEqual(rows[0]["FDA_Regulated_Device"], "False")
            self.assertEqual(rows[0]["Conditions"], "Disease A; Disease B")
            self.assertEqual(rows[0]["Intervention_Names"], "Example Drug")
            self.assertEqual(
                rows[0]["Eligibility_Criteria"],
                'Inclusion criteria: * Age 18 or older, with consent.  Exclusion criteria: * "Prior treatment".',
            )
            self.assertEqual(rows[1]["Eligibility_Criteria"], "")
            expected_module_fields = {
                "Condition_Keywords": "Keyword A; Keyword B",
                "Eligibility_Healthy_Volunteers": "False",
                "Eligibility_Sex": "ALL",
                "Eligibility_Gender_Based": "False",
                "Eligibility_Gender_Description": "Reported description",
                "Eligibility_Minimum_Age": "18 Years",
                "Eligibility_Maximum_Age": "75 Years",
                "Eligibility_Standard_Ages": "ADULT; OLDER_ADULT",
                "Eligibility_Study_Population": "Adults, with confirmed diagnosis",
                "Eligibility_Sampling_Method": "NON_PROBABILITY_SAMPLE",
            }
            self.assertEqual({key: rows[0][key] for key in expected_module_fields}, expected_module_fields)
            self.assertTrue(all(rows[1][key] == "" for key in expected_module_fields))
            self.assertEqual(rows[1]["Conditions"], "")
            self.assertEqual(rows[0]["Enrollment_Count"], "42")
            self.assertEqual(rows[0]["Enrollment_Type"], "ACTUAL")
            self.assertEqual(rows[1]["Enrollment_Count"], "")
            self.assertEqual(rows[0]["Countries"], "Canada; United States")
            self.assertEqual(rows[0]["Locations_Count"], "4")
            self.assertEqual(rows[0]["Site_Statuses"], "COMPLETED: 1; RECRUITING: 2")
            with scraper.save_to_jsonl().open(encoding="utf-8") as file:
                self.assertEqual([json.loads(line) for line in file], [
                    {"NCT_ID": "NCT00000001", "study": study},
                    {"NCT_ID": "NCT00000002", "study": later_study},
                ])
            self.assertIn("Total Enrollment: 42", scraper.save_summary_report().read_text(encoding="utf-8"))
            self.assertEqual(json.loads(scraper.save_to_json().read_text(encoding="utf-8")), [study, later_study])

    @patch("scripts.roche_studies_scraper.time.sleep")
    def test_incomplete_pagination_keeps_existing_exports(self, _sleep):
        for pages in (
            [{"studies": [{}], "nextPageToken": "next", "totalCount": 2}, {}],
            [{"studies": [{}], "totalCount": 2}],
        ):
            with self.subTest(pages=pages), tempfile.TemporaryDirectory() as output_dir:
                scraper = RocheStudiesScraper(output_dir)
                existing = scraper.output_dir / "roche_studies.csv"
                existing.write_text("existing", encoding="utf-8")
                with patch.object(scraper, "fetch_studies_page", side_effect=pages):
                    result = scraper.run()
                self.assertFalse(result["success"])
                self.assertEqual(existing.read_text(encoding="utf-8"), "existing")
                self.assertFalse((scraper.output_dir / "roche_studies.json").exists())
                self.assertFalse((scraper.output_dir / "roche_studies.jsonl").exists())

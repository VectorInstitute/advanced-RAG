"""
ClinicalTrials.gov API Scraper for Roche-Sponsored and Roche-Adjacent Studies

This script pulls ALL available data for Roche-sponsored or Roche-adjacent studies from the
ClinicalTrials.gov REST API (v2) following the official API documentation.

OPTIMIZED FOR RAG (Retrieval Augmented Generation):
- Retrieves COMPLETE study data (all fields, all nested information)
- Includes full protocol sections with all modules
- Preserves markdown-formatted descriptions
- Ready for vectorization and semantic search
- Suitable for knowledge base and LLM enhancement

Roche-adjacent means:
- Roche as lead sponsor
- Roche as collaborator
- Roche subsidiary companies (Genentech, Penzyme, etc.)
"""

import json
import csv
import requests
import time
from collections import Counter
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path

if __package__:
    from .study_paths import SCRAPE_DIR
    from .study_documents import add_document_urls
else:
    from study_paths import SCRAPE_DIR
    from study_documents import add_document_urls

# API Configuration
API_BASE_URL = "https://clinicaltrials.gov/api/v2"
STUDIES_ENDPOINT = f"{API_BASE_URL}/studies"

# Roche companies and subsidiaries to search for
ROCHE_ENTITIES = [
    "Roche",
    "Genentech",
    "Chugai",
    "Penzyme",
    "Carmot",
    "Flatiron",
    "Foundation Medicine",
    "InterVivo",
    "Virobay",
    "Sensei",
    "Tizona",
]


def _csv_cell(value: Any) -> Any:
    if isinstance(value, list):
        value = "; ".join(value)
    if isinstance(value, str):
        value = " ".join(value.splitlines()).strip()
        if value.startswith(("=", "+", "-", "@")):
            value = "'" + value
        # Count UTF-16 code units conservatively for Excel.
        if len(value.encode("utf-16-le")) // 2 > 32767:
            return "[See full record in roche_studies.jsonl]"
    return value


def _enrollment_count(protocol: Dict[str, Any]) -> Optional[int]:
    return protocol.get("designModule", {}).get("enrollmentInfo", {}).get("count")


class RocheStudiesScraper:
    """Scraper for Roche-related clinical trials from ClinicalTrials.gov API"""

    def __init__(self, output_dir: str = str(SCRAPE_DIR)):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.all_studies = []
        self.failed_requests = []

    def build_sponsor_query(self) -> str:
        """
        Build Essie expression query for Roche and related entities.
        
        Returns:
            Query string in Essie expression syntax
        """
        # Create OR query for all Roche entities
        sponsor_terms = " OR ".join(ROCHE_ENTITIES)
        return sponsor_terms

    def fetch_studies_page(
        self,
        page_token: Optional[str] = None,
        page_size: int = 1000,
        query_spons: str = "",
    ) -> Dict[str, Any]:
        """
        Fetch a page of studies from the API.
        
        Args:
            page_token: Token for pagination
            page_size: Number of studies per page (max 1000)
            query_spons: Sponsor query in Essie syntax
            
        Returns:
            API response as dictionary
        """
        params = {
            "format": "json",
            "pageSize": page_size,
            "countTotal": "true" if page_token is None else "false",
            "markupFormat": "markdown",
        }

        if query_spons:
            params["query.spons"] = query_spons

        if page_token:
            params["pageToken"] = page_token

        # Request ALL available fields for comprehensive data retrieval
        # By NOT specifying fields parameter, the API returns all fields
        # This is essential for RAG/knowledge base systems that need complete information
        # If needed to optimize, you can specify: params["fields"] = "ProtocolSection"
        # But for maximum data: we omit the fields parameter entirely

        try:
            print(f"Fetching page (token: {page_token[:20] if page_token else 'first'}...)")
            response = self.session.get(STUDIES_ENDPOINT, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            print(f"Error fetching studies: {e}")
            self.failed_requests.append({"page_token": page_token, "error": str(e)})
            return {}

    def scrape_all_studies(self) -> List[Dict[str, Any]]:
        """
        Scrape all Roche-related studies across all pages.
        
        Returns:
            List of study objects
        """
        print("=" * 80)
        print("ClinicalTrials.gov API Scraper - Roche Studies")
        print("=" * 80)
        print(f"Searching for studies from: {', '.join(ROCHE_ENTITIES)}")
        print()

        sponsor_query = self.build_sponsor_query()
        self.failed_requests.clear()
        all_studies = []
        page_token = None
        page_num = 1
        total_count = None

        while True:
            response = self.fetch_studies_page(
                page_token=page_token, page_size=1000, query_spons=sponsor_query
            )

            if not isinstance(response.get("studies"), list):
                if not self.failed_requests:
                    self.failed_requests.append({
                        "page_token": page_token,
                        "error": "API response did not contain a studies list",
                    })
                print("Could not retrieve a valid studies page. Stopping pagination.")
                break

            studies = response["studies"]
            for study in studies:
                add_document_urls(study)
            all_studies.extend(studies)

            if page_num == 1 and "totalCount" in response:
                total_count = response["totalCount"]
                print(f"Total studies found: {total_count}")
                print()

            print(
                f"Page {page_num}: Retrieved {len(studies)} studies "
                f"(Total so far: {len(all_studies)})"
            )

            # Check if there's a next page
            page_token = response.get("nextPageToken")
            if not page_token:
                print("Reached last page.")
                break

            page_num += 1
            # Rate limiting - be respectful to the API
            time.sleep(0.5)

        if not self.failed_requests and total_count is not None and len(all_studies) != total_count:
            message = f"API reported {total_count} studies, but {len(all_studies)} were retrieved"
            print(f"Error: {message}")
            self.failed_requests.append({"error": message})

        self.all_studies = all_studies
        print()
        print(f"Total studies retrieved: {len(all_studies)}")
        return all_studies

    def extract_study_details(self, study: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract the fixed set of fields used in the study index.
        
        Args:
            study: Study object from API
            
        Returns:
            Study index values before CSV formatting
        """
        protocol = study.get("protocolSection", {})
        identification = protocol.get("identificationModule", {})
        status = protocol.get("statusModule", {})
        sponsor = protocol.get("sponsorCollaboratorsModule", {})
        design = protocol.get("designModule", {})
        oversight = protocol.get("oversightModule", {})
        locations = protocol.get("contactsLocationsModule", {}).get("locations", [])
        eligibility = protocol.get("eligibilityModule")
        if not isinstance(eligibility, dict):
            eligibility = {}
        conditions = protocol.get("conditionsModule")
        if not isinstance(conditions, dict):
            conditions = {}
        nct_id = identification.get("nctId", "")
        lead_sponsor = sponsor.get("leadSponsor", {})
        primary_completion = status.get("primaryCompletionDateStruct", {})
        interventions = protocol.get("armsInterventionsModule", {}).get("interventions", [])
        site_statuses = Counter(location["status"] for location in locations if location.get("status"))

        return {
            "NCT_ID": nct_id,
            "Brief_Title": identification.get("briefTitle", ""),
            "Official_Title": identification.get("officialTitle", ""),
            "Overall_Status": status.get("overallStatus", ""),
            "Why_Stopped": status.get("whyStopped"),
            "Status_Verified_Date": status.get("statusVerifiedDate", ""),
            "Phase": design.get("phases", []),
            "Study_Type": design.get("studyType", ""),
            "Primary_Completion_Date": primary_completion.get("date"),
            "Primary_Completion_Date_Type": primary_completion.get("type"),
            "Start_Date": status.get("startDateStruct", {}).get("date"),
            "Enrollment_Count": _enrollment_count(protocol),
            "Enrollment_Type": design.get("enrollmentInfo", {}).get("type"),
            "Lead_Sponsor": lead_sponsor.get("name"),
            "Lead_Sponsor_Class": lead_sponsor.get("class"),
            "Sponsors_and_Collaborators": [
                entity["name"] for entity in [lead_sponsor, *sponsor.get("collaborators", [])]
                if entity.get("name")
            ],
            "Conditions": conditions.get("conditions"),
            "Condition_Keywords": conditions.get("keywords"),
            "Intervention_Names": [item["name"] for item in interventions if item.get("name")],
            "Eligibility_Criteria": eligibility.get("eligibilityCriteria"),
            "Eligibility_Healthy_Volunteers": eligibility.get("healthyVolunteers"),
            "Eligibility_Sex": eligibility.get("sex"),
            "Eligibility_Gender_Based": eligibility.get("genderBased"),
            "Eligibility_Gender_Description": eligibility.get("genderDescription"),
            "Eligibility_Minimum_Age": eligibility.get("minimumAge"),
            "Eligibility_Maximum_Age": eligibility.get("maximumAge"),
            "Eligibility_Standard_Ages": eligibility.get("stdAges"),
            "Eligibility_Study_Population": eligibility.get("studyPopulation"),
            "Eligibility_Sampling_Method": eligibility.get("samplingMethod"),
            "FDA_Regulated_Drug": oversight.get("isFdaRegulatedDrug"),
            "FDA_Regulated_Device": oversight.get("isFdaRegulatedDevice"),
            "Has_Results": study.get("hasResults"),
            "Countries": sorted({location["country"] for location in locations if location.get("country")}),
            "Locations_Count": len(locations),
            "Site_Statuses": [f"{status}: {count}" for status, count in sorted(site_statuses.items())],
            "Study_URL": f"https://clinicaltrials.gov/study/{nct_id}" if nct_id else "",
            "Document_URLs": add_document_urls(study),
        }

    def save_to_json(self, filename: str = "roche_studies.json") -> Path:
        """
        Save all studies to JSON file.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to output file
        """
        output_file = self.output_dir / filename
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(self.all_studies, f, indent=2, ensure_ascii=False)
        print(f"JSON saved to: {output_file}")
        return output_file

    def save_to_jsonl(self, filename: str = "roche_studies.jsonl") -> Path:
        """Save each complete study with its NCT ID on one UTF-8 line."""
        output_file = self.output_dir / filename
        with output_file.open("w", encoding="utf-8", newline="\n") as file:
            for study in self.all_studies:
                nct_id = study["protocolSection"]["identificationModule"]["nctId"]
                record = {"NCT_ID": nct_id, "study": study}
                file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"JSON Lines saved to: {output_file}")
        return output_file

    def save_to_csv(self, filename: str = "roche_studies.csv") -> Optional[Path]:
        """
        Save the spreadsheet-friendly study index to CSV.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to output file, or None when there are no studies
        """
        if not self.all_studies:
            print("No studies to save.")
            return None

        output_file = self.output_dir / filename
        with open(output_file, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(self.extract_study_details({})))
            writer.writeheader()
            for study in self.all_studies:
                details = self.extract_study_details(study)
                protocol = study.get("protocolSection", {})
                for module in ("eligibilityModule", "conditionsModule"):
                    if not isinstance(protocol.get(module), dict):
                        print(f"Warning: {details['NCT_ID'] or '(unknown NCT ID)'}: "
                              f"missing or invalid {module}; leaving its CSV fields blank.")
                writer.writerow({key: _csv_cell(value) for key, value in details.items()})
        print(f"CSV saved to: {output_file}")

        return output_file

    def save_summary_report(self, filename: str = "roche_studies_summary.txt") -> Path:
        """
        Generate a summary report of the scraping results.
        
        Args:
            filename: Output filename
            
        Returns:
            Path to output file
        """
        output_file = self.output_dir / filename
        
        # Analyze status distribution
        status_counts = {}
        phase_counts = {}
        study_type_counts = {}
        
        for study in self.all_studies:
            protocol = study.get("protocolSection", {})
            status = protocol.get("statusModule", {}).get("overallStatus", "Unknown")
            design = protocol.get("designModule", {})
            phases = design.get("phases", [])
            study_type = design.get("studyType", "Unknown")
            
            status_counts[status] = status_counts.get(status, 0) + 1
            study_type_counts[study_type] = study_type_counts.get(study_type, 0) + 1
            
            for phase in phases:
                phase_counts[phase] = phase_counts.get(phase, 0) + 1

        with open(output_file, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write("ROCHE CLINICAL TRIALS SUMMARY REPORT\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Data Source: ClinicalTrials.gov REST API v2\n")
            f.write(f"Search Terms: {', '.join(ROCHE_ENTITIES)}\n\n")

            f.write(f"TOTAL STUDIES FOUND: {len(self.all_studies)}\n\n")

            f.write("OVERALL STATUS DISTRIBUTION:\n")
            f.write("-" * 40 + "\n")
            for status, count in sorted(status_counts.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {status}: {count}\n")
            f.write("\n")

            f.write("STUDY TYPE DISTRIBUTION:\n")
            f.write("-" * 40 + "\n")
            for study_type, count in sorted(study_type_counts.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {study_type}: {count}\n")
            f.write("\n")

            f.write("PHASE DISTRIBUTION:\n")
            f.write("-" * 40 + "\n")
            for phase, count in sorted(phase_counts.items(), key=lambda x: x[1], reverse=True):
                f.write(f"  {phase}: {count}\n")
            f.write("\n")

            f.write("ENROLLMENT STATISTICS:\n")
            f.write("-" * 40 + "\n")
            enrollments = [
                _enrollment_count(study.get("protocolSection", {}))
                for study in self.all_studies
            ]
            enrollments = [e for e in enrollments if e is not None]
            if enrollments:
                f.write(f"  Total Enrollment: {sum(enrollments)}\n")
                f.write(f"  Average Enrollment: {sum(enrollments) / len(enrollments):.1f}\n")
                f.write(f"  Max Enrollment: {max(enrollments)}\n")
            f.write("\n")

            f.write("STUDIES WITH RESULTS:\n")
            f.write("-" * 40 + "\n")
            studies_with_results = sum(1 for study in self.all_studies if study.get("hasResults"))
            f.write(f"  {studies_with_results} of {len(self.all_studies)} studies have results\n")
            f.write("\n")

            if self.failed_requests:
                f.write("FAILED REQUESTS:\n")
                f.write("-" * 40 + "\n")
                for failure in self.failed_requests:
                    f.write(f"  {failure}\n")

        print(f"Summary report saved to: {output_file}")
        return output_file

    def run(self) -> Dict[str, Any]:
        """
        Run the complete scraping pipeline.
        
        Returns:
            Dictionary with output file paths and statistics
        """
        # Scrape all studies
        self.scrape_all_studies()

        if self.failed_requests:
            print("\nScrape incomplete. Existing exports were not changed.")
            return {
                "success": False,
                "message": "Scrape incomplete",
                "total_studies": len(self.all_studies),
                "failed_requests": len(self.failed_requests),
            }

        if not self.all_studies:
            print("\nNo studies found.")
            return {"success": False, "message": "No studies found"}

        # Save outputs
        json_file = self.save_to_json()
        jsonl_file = self.save_to_jsonl()
        csv_file = self.save_to_csv()
        summary_file = self.save_summary_report()

        result = {
            "success": True,
            "total_studies": len(self.all_studies),
            "json_file": str(json_file),
            "jsonl_file": str(jsonl_file),
            "csv_file": str(csv_file),
            "summary_file": str(summary_file),
            "failed_requests": len(self.failed_requests),
        }

        print("\n" + "=" * 80)
        print("SCRAPING COMPLETE")
        print("=" * 80)
        print(f"Total studies retrieved: {result['total_studies']}")
        print(f"Output files:")
        print(f"  - JSON: {json_file}")
        print(f"  - JSON Lines: {jsonl_file}")
        print(f"  - CSV: {csv_file}")
        print(f"  - Summary: {summary_file}")
        print("=" * 80)

        return result


if __name__ == "__main__":
    # Initialize scraper
    scraper = RocheStudiesScraper()

    # Run the scraping pipeline
    result = scraper.run()
    if not result["success"]:
        raise SystemExit(1)

"""
Utility script to analyze Roche clinical trials data

This script provides examples of how to:
- Load and parse the scraped data
- Filter studies by various criteria
- Analyze trends and statistics
- Export subsets of data
"""

import json
import csv
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime
from typing import List, Dict, Any

if __package__:
    from .study_paths import ANALYSIS_DIR, STUDIES_JSON
    from .study_documents import add_document_urls
else:
    from study_paths import ANALYSIS_DIR, STUDIES_JSON
    from study_documents import add_document_urls


class RocheStudiesAnalyzer:
    """Analyzer for Roche clinical trials data"""

    def __init__(self, json_file: str = str(STUDIES_JSON)):
        """
        Initialize analyzer and load data.
        
        Args:
            json_file: Path to JSON file from scraper
        """
        self.json_file = Path(json_file)
        self.studies = []
        self.load_data()

    def load_data(self):
        """Load studies from JSON file."""
        if not self.json_file.exists():
            raise FileNotFoundError(f"File not found: {self.json_file}")
        
        print(f"Loading data from {self.json_file}...")
        with open(self.json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.studies = data
        print(f"Loaded {len(self.studies)} studies")

    def filter_by_status(self, status: str) -> List[Dict[str, Any]]:
        """
        Filter studies by overall status.
        
        Args:
            status: Status value (e.g., 'COMPLETED', 'RECRUITING')
            
        Returns:
            List of matching studies
        """
        filtered = []
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            overall_status = protocol.get("statusModule", {}).get("overallStatus", "")
            if overall_status == status:
                filtered.append(study)
        return filtered

    def filter_by_phase(self, phase: str) -> List[Dict[str, Any]]:
        """
        Filter studies by phase.
        
        Args:
            phase: Phase value (e.g., 'PHASE1', 'PHASE2', 'PHASE3')
            
        Returns:
            List of matching studies
        """
        filtered = []
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            phases = protocol.get("designModule", {}).get("phases", [])
            if phase in phases:
                filtered.append(study)
        return filtered

    def filter_active_recruiting(self) -> List[Dict[str, Any]]:
        """
        Get all actively recruiting studies.
        
        Returns:
            List of recruiting studies
        """
        statuses = ["RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION"]
        filtered = []
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            status = protocol.get("statusModule", {}).get("overallStatus", "")
            if status in statuses:
                filtered.append(study)
        return filtered

    def filter_with_results(self) -> List[Dict[str, Any]]:
        """
        Get studies that have posted results.
        
        Returns:
            List of studies with results
        """
        return [study for study in self.studies if study.get("hasResults", False)]

    def filter_by_intervention(self, keywords: List[str]) -> List[Dict[str, Any]]:
        """
        Filter studies by intervention keywords.
        
        Args:
            keywords: List of keywords to search for
            
        Returns:
            List of matching studies
        """
        filtered = []
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            brief_title = protocol.get("identificationModule", {}).get("briefTitle", "").lower()
            official_title = protocol.get("identificationModule", {}).get("officialTitle", "").lower()
            
            # Check if any keyword is in titles
            match = any(
                keyword.lower() in brief_title or keyword.lower() in official_title
                for keyword in keywords
            )
            if match:
                filtered.append(study)
        
        return filtered

    def get_study_summary(self, study: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract key information from a study.
        
        Args:
            study: Study object
            
        Returns:
            Dictionary with key study information
        """
        protocol = study.get("protocolSection", {})
        identification = protocol.get("identificationModule", {})
        status = protocol.get("statusModule", {})
        design = protocol.get("designModule", {})
        sponsor = protocol.get("sponsorCollaboratorsModule", {})

        return {
            "NCT_ID": identification.get("nctId", ""),
            "Title": identification.get("briefTitle", ""),
            "Status": status.get("overallStatus", ""),
            "Phase": design.get("phases", []),
            "Study_Type": design.get("studyType", ""),
            "Lead_Sponsor": sponsor.get("leadSponsor", {}).get("name", ""),
            "Has_Results": study.get("hasResults", False),
            "Document_URLs": add_document_urls(study),
        }

    def print_studies(self, studies: List[Dict[str, Any]], limit: int = 10):
        """
        Print studies in a readable format.
        
        Args:
            studies: List of study objects
            limit: Maximum number to print
        """
        for i, study in enumerate(studies[:limit], 1):
            summary = self.get_study_summary(study)
            print(f"\n{i}. {summary['NCT_ID']}: {summary['Title']}")
            print(f"   Status: {summary['Status']}")
            print(f"   Phase: {summary['Phase']}")
            print(f"   Lead Sponsor: {summary['Lead_Sponsor']}")
            print(f"   Has Results: {summary['Has_Results']}")

    def export_filtered_data(self, studies: List[Dict[str, Any]], output_file: str):
        """
        Export filtered studies to JSON file.
        
        Args:
            studies: List of study objects
            output_file: Output filename
        """
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(studies, f, indent=2, ensure_ascii=False)
        print(f"Exported {len(studies)} studies to {output_file}")

    def export_to_csv(self, studies: List[Dict[str, Any]], output_file: str):
        """
        Export filtered studies to CSV file.
        
        Args:
            studies: List of study objects
            output_file: Output filename
        """
        if not studies:
            print("No studies to export")
            return

        # Extract summaries
        summaries = [self.get_study_summary(study) for study in studies]

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            fieldnames = summaries[0].keys()
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summaries)

        print(f"Exported {len(studies)} studies to {output_file}")

    def analyze_sponsor_distribution(self) -> Dict[str, int]:
        """
        Analyze distribution of studies by lead sponsor.
        
        Returns:
            Dictionary with sponsor names and study counts
        """
        sponsors = Counter()
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            sponsor = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {})
            sponsor_name = sponsor.get("name", "Unknown")
            sponsors[sponsor_name] += 1

        return dict(sponsors.most_common(20))

    def analyze_status_distribution(self) -> Dict[str, int]:
        """
        Analyze distribution by study status.
        
        Returns:
            Dictionary with status values and counts
        """
        statuses = Counter()
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            status = protocol.get("statusModule", {}).get("overallStatus", "Unknown")
            statuses[status] += 1

        return dict(sorted(statuses.items(), key=lambda x: x[1], reverse=True))

    def analyze_therapeutic_areas(self) -> Dict[str, int]:
        """
        Analyze therapeutic areas based on condition keywords.
        
        Returns:
            Dictionary with therapy area and counts
        """
        # Map keywords to therapeutic areas
        area_keywords = {
            "Cancer": ["cancer", "tumor", "carcinoma", "lymphoma", "leukemia"],
            "Cardiovascular": ["heart", "cardiac", "hypertension", "arrhythmia", "heart failure"],
            "Respiratory": ["asthma", "copd", "pulmonary", "cystic fibrosis"],
            "Autoimmune": ["rheumatoid", "lupus", "psoriasis", "crohn", "ulcerative"],
            "Infectious": ["hiv", "hepatitis", "influenza", "coronavirus", "covid"],
            "Neurology": ["alzheimer", "parkinson", "multiple sclerosis", "epilepsy", "neuropathy"],
            "Hematology": ["hemophilia", "anemia", "thrombosis", "bleeding"],
        }

        area_counts = {area: 0 for area in area_keywords}

        for study in self.studies:
            protocol = study.get("protocolSection", {})
            brief_title = protocol.get("identificationModule", {}).get("briefTitle", "").lower()
            
            for area, keywords in area_keywords.items():
                if any(keyword in brief_title for keyword in keywords):
                    area_counts[area] += 1
                    break  # Count each study only once

        return {area: count for area, count in area_counts.items() if count > 0}


def main():
    """Run analysis examples."""
    
    print("=" * 80)
    print("ROCHE CLINICAL TRIALS - ANALYSIS EXAMPLES")
    print("=" * 80)
    print()

    # Initialize analyzer
    analyzer = RocheStudiesAnalyzer()
    print()

    # Example 1: Get recruiting studies
    print("=" * 80)
    print("EXAMPLE 1: Actively Recruiting Studies")
    print("=" * 80)
    recruiting = analyzer.filter_active_recruiting()
    print(f"Found {len(recruiting)} recruiting studies\n")
    analyzer.print_studies(recruiting, limit=5)
    print()

    # Example 2: Studies with results
    print("=" * 80)
    print("EXAMPLE 2: Studies With Posted Results")
    print("=" * 80)
    with_results = analyzer.filter_with_results()
    print(f"Found {len(with_results)} studies with results\n")
    analyzer.print_studies(with_results, limit=5)
    print()

    # Example 3: Phase 3 trials
    print("=" * 80)
    print("EXAMPLE 3: Phase 3 Clinical Trials")
    print("=" * 80)
    phase3 = analyzer.filter_by_phase("PHASE3")
    print(f"Found {len(phase3)} Phase 3 studies\n")
    analyzer.print_studies(phase3, limit=5)
    print()

    # Example 4: Cancer trials
    print("=" * 80)
    print("EXAMPLE 4: Cancer-Related Trials")
    print("=" * 80)
    cancer = analyzer.filter_by_intervention(["cancer", "tumor", "carcinoma"])
    print(f"Found {len(cancer)} cancer-related studies\n")
    analyzer.print_studies(cancer, limit=5)
    print()

    # Example 5: Sponsor distribution
    print("=" * 80)
    print("EXAMPLE 5: Top Lead Sponsors")
    print("=" * 80)
    sponsors = analyzer.analyze_sponsor_distribution()
    for sponsor, count in list(sponsors.items())[:10]:
        print(f"  {sponsor}: {count} studies")
    print()

    # Example 6: Status distribution
    print("=" * 80)
    print("EXAMPLE 6: Status Distribution")
    print("=" * 80)
    statuses = analyzer.analyze_status_distribution()
    for status, count in statuses.items():
        print(f"  {status}: {count}")
    print()

    # Example 7: Therapeutic areas
    print("=" * 80)
    print("EXAMPLE 7: Therapeutic Area Distribution")
    print("=" * 80)
    areas = analyzer.analyze_therapeutic_areas()
    for area, count in sorted(areas.items(), key=lambda x: x[1], reverse=True):
        print(f"  {area}: {count} studies")
    print()

    # Export examples
    print("=" * 80)
    print("EXPORTING FILTERED DATA")
    print("=" * 80)
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    analyzer.export_filtered_data(recruiting, str(ANALYSIS_DIR / "recruiting_studies.json"))
    analyzer.export_to_csv(with_results, str(ANALYSIS_DIR / "studies_with_results.csv"))
    analyzer.export_to_csv(phase3, str(ANALYSIS_DIR / "phase3_trials.csv"))
    print()

    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()

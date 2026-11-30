"""
RAG (Retrieval Augmented Generation) Data Preparation Tool
For ClinicalTrials.gov Roche Studies Dataset

This module provides tools to prepare clinical trial data for RAG systems,
vectorization, and semantic search enhancement for LLMs.

Key features:
- Extract embeddings-ready text from complex nested structures
- Prepare documents for vector databases (Pinecone, Weaviate, etc.)
- Generate metadata for retrieval filtering
- Create semantic chunks for better retrieval
"""

import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
from collections import defaultdict

if __package__:
    from .study_paths import RAG_DIR, STUDIES_JSON
    from .study_documents import add_document_urls
else:
    from study_paths import RAG_DIR, STUDIES_JSON
    from study_documents import add_document_urls


class RocheStudiesRAGPreparer:
    """Prepare Roche studies data for RAG/LLM systems"""

    def __init__(self, json_file: str = str(STUDIES_JSON)):
        """
        Initialize RAG preparer.
        
        Args:
            json_file: Path to complete JSON file from scraper
        """
        self.json_file = Path(json_file)
        self.studies = []
        self.load_data()

    def load_data(self):
        """Load studies from JSON file."""
        if not self.json_file.exists():
            raise FileNotFoundError(f"File not found: {self.json_file}")
        
        print(f"Loading comprehensive data from {self.json_file}...")
        with open(self.json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        self.studies = data
        print(f"Loaded {len(self.studies)} studies with complete protocol data")

    def extract_comprehensive_text(self, study: Dict[str, Any]) -> str:
        """
        Extract all readable text from a study for RAG indexing.
        
        Args:
            study: Study object with complete protocol data
            
        Returns:
            Comprehensive text concatenation of all study information
        """
        texts = []
        protocol = study.get("protocolSection", {})

        # Identification Information
        identification = protocol.get("identificationModule", {})
        if identification.get("nctId"):
            texts.append(f"Study ID: {identification['nctId']}")
        if identification.get("briefTitle"):
            texts.append(f"Brief Title: {identification['briefTitle']}")
        if identification.get("officialTitle"):
            texts.append(f"Official Title: {identification['officialTitle']}")
        if identification.get("orgStudyIdInfo"):
            org_id = identification["orgStudyIdInfo"]
            texts.append(f"Organization Study ID: {org_id.get('id', '')}")
        if identification.get("secondaryIdInfos"):
            for sec_id in identification["secondaryIdInfos"]:
                texts.append(f"Secondary ID: {sec_id.get('id', '')}")

        # Status Information
        status = protocol.get("statusModule", {})
        if status.get("overallStatus"):
            texts.append(f"Status: {status['overallStatus']}")
        if status.get("statusVerifiedDate"):
            texts.append(f"Status Verified: {status['statusVerifiedDate']}")
        if status.get("startDateStruct"):
            start = status["startDateStruct"]
            texts.append(f"Start Date: {start.get('date', '')} ({start.get('type', '')})")
        if status.get("primaryCompletionDateStruct"):
            primary = status["primaryCompletionDateStruct"]
            texts.append(f"Primary Completion: {primary.get('date', '')} ({primary.get('type', '')})")
        if status.get("completionDateStruct"):
            completion = status["completionDateStruct"]
            texts.append(f"Completion: {completion.get('date', '')} ({completion.get('type', '')})")

        # Design Information
        design = protocol.get("designModule", {})
        if design.get("studyType"):
            texts.append(f"Study Type: {design['studyType']}")
        if design.get("phases"):
            texts.append(f"Phases: {', '.join(design['phases'])}")
        if design.get("designInfo"):
            info = design["designInfo"]
            if info.get("allocation"):
                texts.append(f"Allocation: {info['allocation']}")
            if info.get("interventionModel"):
                texts.append(f"Intervention Model: {info['interventionModel']}")
            if info.get("primaryPurpose"):
                texts.append(f"Primary Purpose: {info['primaryPurpose']}")
            if info.get("maskingInfo"):
                masking = info["maskingInfo"]
                texts.append(f"Masking: {masking.get('masking', '')}")
                if masking.get("whoMasked"):
                    texts.append(f"Who Masked: {', '.join(masking['whoMasked'])}")
        if design.get("enrollmentInfo"):
            enroll = design["enrollmentInfo"]
            texts.append(f"Enrollment: {enroll.get('enrollmentCount', 0)} ({enroll.get('enrollmentType', '')})")

        # Enrollment
        enrollment = protocol.get("enrollmentModule", {})
        if enrollment.get("enrollmentCount"):
            texts.append(f"Total Enrollment: {enrollment['enrollmentCount']}")

        # Sponsor & Collaborators
        sponsor = protocol.get("sponsorCollaboratorsModule", {})
        if sponsor.get("leadSponsor"):
            lead = sponsor["leadSponsor"]
            texts.append(f"Lead Sponsor: {lead.get('name', '')} ({lead.get('type', '')})")
        if sponsor.get("collaborators"):
            for collab in sponsor["collaborators"]:
                texts.append(f"Collaborator: {collab.get('name', '')} ({collab.get('type', '')})")

        # Contacts & Locations
        contacts = protocol.get("contactsLocationsModule", {})
        if contacts.get("overallOfficials"):
            for official in contacts["overallOfficials"]:
                texts.append(f"Official: {official.get('name', '')} - {official.get('roleTitle', '')} at {official.get('affiliation', '')}")
        if contacts.get("locations"):
            for loc in contacts["locations"]:
                facility = loc.get("facility", "")
                city = loc.get("city", "")
                state = loc.get("state", "")
                country = loc.get("country", "")
                location_str = f"{facility}, {city}, {state}, {country}".replace(", ,", ",").replace(", , ", ", ")
                if facility or city or country:
                    texts.append(f"Location: {location_str}")
        if contacts.get("countries"):
            texts.append(f"Countries: {', '.join(contacts['countries'])}")

        # Conditions
        conditions = protocol.get("conditionsModule", {})
        if conditions.get("conditions"):
            texts.append(f"Conditions: {', '.join(conditions['conditions'])}")
        if conditions.get("keywords"):
            texts.append(f"Keywords: {', '.join(conditions['keywords'])}")

        # Interventions
        interventions = protocol.get("armsInterventionsModule", {})
        if interventions.get("interventions"):
            for interv in interventions["interventions"]:
                texts.append(f"Intervention: {interv.get('name', '')} ({interv.get('type', '')}) - {interv.get('description', '')}")
        if interventions.get("armGroups"):
            for arm in interventions["armGroups"]:
                texts.append(f"Arm: {arm.get('label', '')} - {arm.get('description', '')}")

        # Outcomes
        outcomes = protocol.get("outcomesModule", {})
        if outcomes.get("primaryOutcomes"):
            for outcome in outcomes["primaryOutcomes"]:
                texts.append(f"Primary Outcome: {outcome.get('measure', '')} (Time: {outcome.get('timeFrame', '')})")
        if outcomes.get("secondaryOutcomes"):
            for outcome in outcomes["secondaryOutcomes"]:
                texts.append(f"Secondary Outcome: {outcome.get('measure', '')} (Time: {outcome.get('timeFrame', '')})")
        if outcomes.get("otherOutcomes"):
            for outcome in outcomes["otherOutcomes"]:
                texts.append(f"Other Outcome: {outcome.get('measure', '')} (Time: {outcome.get('timeFrame', '')})")

        # Eligibility
        eligibility = protocol.get("eligibilityModule", {})
        if eligibility.get("eligibilityCriteria"):
            criteria = eligibility["eligibilityCriteria"]
            # Markdown format is preserved
            texts.append(f"Eligibility Criteria: {criteria}")
        if eligibility.get("sexAndGender"):
            sg = eligibility["sexAndGender"]
            if sg.get("sex"):
                texts.append(f"Sex: {sg['sex']}")
            if sg.get("gendersAccepted"):
                texts.append(f"Genders Accepted: {', '.join(sg.get('gendersAccepted', []))}")
        if eligibility.get("ageGroup"):
            age = eligibility["ageGroup"]
            texts.append(f"Age: {age}")
        if eligibility.get("populationDescription"):
            texts.append(f"Population: {eligibility['populationDescription']}")

        # Results Info (if available)
        results_info = protocol.get("resultsSection", {})
        if study.get("hasResults"):
            texts.append("Results: Available")
            if results_info.get("participantFlowModule"):
                texts.append("Study includes participant flow data")
            if results_info.get("outcomeMeasuresModule"):
                texts.append("Study includes outcome measures data")
            if results_info.get("adverseEventsModule"):
                texts.append("Study includes adverse events data")

        return "\n".join(texts)

    def create_rag_documents(self) -> List[Dict[str, Any]]:
        """
        Create documents optimized for RAG/vectorization.
        
        Each document contains the full study information plus metadata
        for efficient retrieval and filtering.
        
        Returns:
            List of RAG-ready document dictionaries
        """
        documents = []
        
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            identification = protocol.get("identificationModule", {})
            status_module = protocol.get("statusModule", {})
            design = protocol.get("designModule", {})
            sponsor = protocol.get("sponsorCollaboratorsModule", {})
            conditions = protocol.get("conditionsModule", {})

            nct_id = identification.get("nctId", "")
            document_urls = add_document_urls(study)
            
            # Create comprehensive text content
            content = self.extract_comprehensive_text(study)
            if document_urls:
                content += "\n" + "\n".join(f"Study Document: {url}" for url in document_urls)
            
            # Extract metadata for filtering
            metadata = {
                "nct_id": nct_id,
                "title": identification.get("briefTitle", ""),
                "status": status_module.get("overallStatus", ""),
                "study_type": design.get("studyType", ""),
                "phases": design.get("phases", []),
                "lead_sponsor": sponsor.get("leadSponsor", {}).get("name", ""),
                "has_results": study.get("hasResults", False),
                "conditions": conditions.get("conditions", []),
                "enrollment": protocol.get("enrollmentModule", {}).get("enrollmentCount", 0),
                "countries": protocol.get("contactsLocationsModule", {}).get("countries", []),
                "document_urls": document_urls,
            }
            
            # Create document
            doc = {
                "id": nct_id,
                "content": content,
                "metadata": metadata,
                "source": "ClinicalTrials.gov",
                "type": "clinical_trial",
            }
            
            documents.append(doc)
        
        return documents

    def save_rag_documents(self, documents: List[Dict[str, Any]], 
                          output_file: str = str(RAG_DIR / "roche_studies_rag.json")) -> Path:
        """
        Save RAG documents to JSON.
        
        Args:
            documents: List of RAG documents
            output_file: Output filename
            
        Returns:
            Path to output file
        """
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(documents, f, indent=2, ensure_ascii=False)
        
        print(f"Saved {len(documents)} RAG documents to {output_path}")
        return output_path

    def create_embedding_batches(self, documents: List[Dict[str, Any]], 
                                 batch_size: int = 100) -> List[List[Dict[str, Any]]]:
        """
        Create batches for vectorization services.
        
        Args:
            documents: List of documents
            batch_size: Size of each batch
            
        Returns:
            List of document batches
        """
        batches = []
        for i in range(0, len(documents), batch_size):
            batch = documents[i:i + batch_size]
            batches.append(batch)
        
        return batches

    def extract_data_statistics(self) -> Dict[str, Any]:
        """
        Extract comprehensive statistics about the dataset.
        
        Returns:
            Dictionary with detailed statistics
        """
        stats = {
            "total_studies": len(self.studies),
            "total_data_completeness": self._calculate_completeness(),
            "fields_available": self._get_available_fields(),
            "data_summary": self._get_data_summary(),
        }
        return stats

    def _calculate_completeness(self) -> Dict[str, float]:
        """Calculate data completeness across all studies."""
        completeness = defaultdict(list)
        
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            
            # Check key sections
            sections = {
                "identification": bool(protocol.get("identificationModule")),
                "status": bool(protocol.get("statusModule")),
                "design": bool(protocol.get("designModule")),
                "enrollment": bool(protocol.get("enrollmentModule")),
                "sponsor": bool(protocol.get("sponsorCollaboratorsModule")),
                "contacts": bool(protocol.get("contactsLocationsModule")),
                "conditions": bool(protocol.get("conditionsModule")),
                "interventions": bool(protocol.get("armsInterventionsModule")),
                "outcomes": bool(protocol.get("outcomesModule")),
                "eligibility": bool(protocol.get("eligibilityModule")),
                "results": bool(protocol.get("resultsSection")),
            }
            
            for section, present in sections.items():
                completeness[section].append(1 if present else 0)
        
        # Calculate percentages
        result = {}
        for section, values in completeness.items():
            percentage = (sum(values) / len(values)) * 100
            result[section] = round(percentage, 1)
        
        return result

    def _get_available_fields(self) -> List[str]:
        """Get list of all available fields in the dataset."""
        fields = set()
        
        if self.studies:
            first_study = self.studies[0]
            protocol = first_study.get("protocolSection", {})
            
            def collect_fields(obj, prefix=""):
                if isinstance(obj, dict):
                    for key, value in obj.items():
                        field_name = f"{prefix}.{key}" if prefix else key
                        fields.add(field_name)
                        if isinstance(value, dict):
                            collect_fields(value, field_name)
                        elif isinstance(value, list) and value and isinstance(value[0], dict):
                            collect_fields(value[0], f"{field_name}[0]")
            
            collect_fields(protocol)
        
        return sorted(list(fields))

    def _get_data_summary(self) -> Dict[str, Any]:
        """Get summary statistics of the data."""
        summary = {
            "status_distribution": defaultdict(int),
            "study_type_distribution": defaultdict(int),
            "phase_distribution": defaultdict(int),
            "top_sponsors": defaultdict(int),
            "top_conditions": defaultdict(int),
        }
        
        for study in self.studies:
            protocol = study.get("protocolSection", {})
            status = protocol.get("statusModule", {}).get("overallStatus", "Unknown")
            study_type = protocol.get("designModule", {}).get("studyType", "Unknown")
            phases = protocol.get("designModule", {}).get("phases", [])
            sponsor = protocol.get("sponsorCollaboratorsModule", {}).get("leadSponsor", {}).get("name", "Unknown")
            conditions = protocol.get("conditionsModule", {}).get("conditions", [])
            
            summary["status_distribution"][status] += 1
            summary["study_type_distribution"][study_type] += 1
            summary["top_sponsors"][sponsor] += 1
            
            for phase in phases:
                summary["phase_distribution"][phase] += 1
            
            for condition in conditions[:3]:  # Top 3 conditions per study
                summary["top_conditions"][condition] += 1
        
        # Convert to sorted dictionaries
        return {
            "status_distribution": dict(sorted(summary["status_distribution"].items(), 
                                              key=lambda x: x[1], reverse=True)),
            "study_type_distribution": dict(sorted(summary["study_type_distribution"].items(), 
                                                  key=lambda x: x[1], reverse=True)),
            "phase_distribution": dict(sorted(summary["phase_distribution"].items(), 
                                            key=lambda x: x[1], reverse=True)),
            "top_sponsors": dict(sorted(summary["top_sponsors"].items(), 
                                       key=lambda x: x[1], reverse=True)[:20]),
            "top_conditions": dict(sorted(summary["top_conditions"].items(), 
                                         key=lambda x: x[1], reverse=True)[:20]),
        }


def main():
    """Prepare RAG documents from complete study data."""
    
    print("=" * 80)
    print("RAG DATA PREPARATION - ClinicalTrials.gov Roche Studies")
    print("=" * 80)
    print()
    
    # Initialize preparer
    preparer = RocheStudiesRAGPreparer()
    print()
    
    # Create RAG documents
    print("Creating RAG-optimized documents...")
    documents = preparer.create_rag_documents()
    print(f"Created {len(documents)} documents ready for vectorization")
    print()
    
    # Save RAG documents
    output_file = preparer.save_rag_documents(documents)
    print(f"RAG documents saved to: {output_file}")
    print()
    
    # Extract statistics
    print("Extracting data statistics...")
    stats = preparer.extract_data_statistics()
    print()
    
    print("=" * 80)
    print("DATA COMPLETENESS")
    print("=" * 80)
    for section, percentage in sorted(stats["total_data_completeness"].items()):
        bar_filled = int(percentage / 5)
        bar_empty = 20 - bar_filled
        bar = "#" * bar_filled + "-" * bar_empty
        print(f"{section:20} [{bar}] {percentage:.1f}%")
    print()
    
    print("=" * 80)
    print("AVAILABLE FIELDS (sample)")
    print("=" * 80)
    fields = stats["fields_available"]
    print(f"Total unique fields: {len(fields)}")
    print("Sample fields:")
    for field in fields[:20]:
        print(f"  - {field}")
    if len(fields) > 20:
        print(f"  ... and {len(fields) - 20} more fields")
    print()
    
    print("=" * 80)
    print("DATA SUMMARY")
    print("=" * 80)
    summary = stats["data_summary"]
    
    print("\nTop 10 Statuses:")
    for status, count in list(summary["status_distribution"].items())[:10]:
        print(f"  {status}: {count}")
    
    print("\nTop 10 Conditions:")
    for condition, count in list(summary["top_conditions"].items())[:10]:
        print(f"  {condition}: {count}")
    
    print()
    print("=" * 80)
    print("RAG PREPARATION COMPLETE")
    print("=" * 80)
    print("Ready for:")
    print("  - Vector embedding (OpenAI, Cohere, etc.)")
    print("  - Vector database storage (Pinecone, Weaviate, Milvus, etc.)")
    print("  - Semantic search enhancement")
    print("  - LLM retrieval augmented generation")
    print()


if __name__ == "__main__":
    main()

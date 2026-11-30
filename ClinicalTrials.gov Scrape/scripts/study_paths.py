from pathlib import Path


OUTPUTS_DIR = Path(__file__).resolve().parents[1] / "outputs"
SCRAPE_DIR = OUTPUTS_DIR / "scrape"
ANALYSIS_DIR = OUTPUTS_DIR / "analysis"
RAG_DIR = OUTPUTS_DIR / "rag"
DOCUMENTS_DIR = OUTPUTS_DIR / "documents"
STUDIES_JSON = SCRAPE_DIR / "roche_studies.json"

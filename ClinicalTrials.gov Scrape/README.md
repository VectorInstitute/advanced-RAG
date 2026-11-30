# ClinicalTrials.gov API Pull - Roche Studies

This project implements a scraper for clinical trials data from [ClinicalTrials.gov](https://clinicaltrials.gov) focusing on Roche-sponsored and Roche-adjacent studies using the official **ClinicalTrials.gov REST API v2**.

## API Documentation Reference

The implementation follows the **ClinicalTrials.gov REST API v2.0.5** as documented in `ctg-oas-v2.yaml` (OpenAPI 3.0.3 specification).

### Key API Details

- **Base URL**: `https://clinicaltrials.gov/api/v2`
- **Main Endpoint**: `/studies` - Retrieves multiple studies with filtering and pagination
- **Response Format**: JSON (default) or CSV
- **API Version**: 2.0.5
- **OpenAPI Spec**: 3.0.3

### API Parameters Used

#### Search Parameters (Query)
- `query.spons` - Sponsor/collaborator search using Essie expression syntax
  - Searches in sponsor and collaborator names
  - Supports OR operators for multiple company names

#### Retrieval Parameters
- `format` - Response format (`json` or `csv`)
- `fields` - Comma/pipe-separated list of fields to retrieve
- `pageSize` - Number of studies per page (default: 10, max: 1000)
- `pageToken` - Pagination token for retrieving next page
- `countTotal` - Include total count in first page response
- `markupFormat` - Format of markup fields (`markdown` or `legacy`)

## Roche Companies Searched

The scraper searches for all of the following Roche entities:
- **Roche**
- **Genentech** (Roche subsidiary)
- **Chugai** (Roche subsidiary)
- **Penzyme** (Roche subsidiary)
- **Carmot** (Roche subsidiary)
- **Flatiron** (Roche subsidiary)
- **Foundation Medicine** (Roche subsidiary)
- **InterVivo** (Roche subsidiary)
- **Virobay** (Roche subsidiary)
- **Sensei** (Roche subsidiary)
- **Tizona** (Roche subsidiary)

To add or modify company search terms, edit the `ROCHE_ENTITIES` list in [roche_studies_scraper.py](scripts/roche_studies_scraper.py).

## Installation

### Requirements
- Python 3.8+
- `requests` library

### Setup

```bash
# Install dependencies
pip install requests

# Navigate to the project directory
cd "advanced-RAG\ClinicalTrials.gov Scrape"
```

The project title is ClinicalTrials.gov API Pull. The directory can be renamed
to `ClinicalTrials.gov API Pull` after releasing any Windows directory locks;
all script output paths remain relative to this project directory.

## Project Layout

- [scripts/](scripts/) - Scraper, analyzer, RAG preparation, and shared paths
- [tests/](tests/) - Scraper regression tests
- [docs/](docs/) - Supporting Markdown guides; start with the [guide index](docs/INDEX.md) or the [RAG guide](docs/RAG_GUIDE.md)
- [outputs/](outputs/) - Generated files (created locally)
- [ctg-oas-v2.yaml](ctg-oas-v2.yaml) - ClinicalTrials.gov API specification

## Usage

### Basic Usage

```bash
python -m scripts.roche_studies_scraper
```

This will:
1. Query the ClinicalTrials.gov API for all Roche-related studies
2. Paginate through all results (up to 1000 per page)
3. Save results in four formats under `outputs/scrape/`:
   - `roche_studies.json` - Complete study records as a JSON array
   - `roche_studies.csv` - Spreadsheet-friendly index, one row per study
   - `roche_studies.jsonl` - One complete API record per line, keyed by `NCT_ID`
   - `roche_studies_summary.txt` - Statistical summary

If a page fails or the number retrieved does not match the API's reported total,
the command reports an incomplete scrape, exits nonzero, and leaves existing exports unchanged.

### Document Availability Inventory

After the study pull completes, query document metadata for every saved NCT ID:

```bash
python -m scripts.study_documents
```

This calls `GET https://clinicaltrials.gov/api/v2/studies/{NCT_ID}?format=json&fields=DocumentSection`.
An empty JSON object or absent `documentSection.largeDocumentModule.largeDocs`
means no posted large documents. HTTP failures and invalid responses are recorded
as errors, not as absence; the command exits nonzero if any study failed.
Transient API errors are retried, with a default 0.5-second delay between studies.

Files under `outputs/documents/`:

- `available_documents.csv`: one row per document, exact API filename, document
  type/label, protocol/SAP/ICF flags, dates, size, CDN URL, and future download path.
- `study_document_status.csv`: every NCT ID, availability, document count,
  protocol availability, and any query error.
- `document_inventory.json`: full document metadata and study statuses.

URLs use `https://cdn.clinicaltrials.gov/large-docs/{LAST_2_DIGITS}/{NCT_ID}/{EXACT_FILENAME}`.
Combined protocol/SAP files are included as protocols. Availability reflects API
metadata only; CDN links are not checked and no PDFs are requested.

For an immediate offline inventory of the existing study pull, or a targeted refresh:

```bash
python -m scripts.study_documents --source saved
python -m scripts.study_documents --nct-id NCT12345678
```

`--input`, `--output-dir`, and `--delay` customize the input, export directory,
and API pacing. Offline results reflect the saved study data, not current availability.
Related documents here means posted `largeDocs`, not external reference URLs.

The reusable `scripts.study_documents.download_documents` function returns a
download plan by default. Future callers must explicitly pass `execute=True`
to fetch files. It selects protocols by default (`protocols_only=False` selects
all posted documents), streams to `outputs/documents/files/<NCT_ID>/<filename>`,
uses temporary `.part` files, and skips existing files. The inventory CLI has
no download switch and never calls this downloader.

### Download Study PDFs

Run the separate downloader after producing the study JSON:

```bash
python -m scripts.download_study_pdfs
```

It reads `outputs/scrape/roche_studies.json` without changing it and downloads
all posted PDF types to `outputs/documents/files/<NCT_ID>/<filename>`. It derives
CDN URLs even from older saved records that do not contain a `url` field. Existing
files are skipped, failed downloads are reported, and the command exits nonzero
if any downloads or document records fail. Retry the command to resume.

Use `--dry-run` to list files without downloading, `--nct-id NCT04236141` to
limit the run to a study (repeat the option for more), `--input` to choose a
saved JSON array, `--output-dir` to change the destination, and `--delay` to
change the default 0.5-second interval between download requests.

### Output Files

Output folders are relative to the project, not the terminal's working directory:

| Folder | Contents |
| --- | --- |
| `outputs/scrape/` | Current study CSV, complete JSON and JSON Lines, and scrape summary |
| `outputs/analysis/` | Recruiting studies, studies with results, and Phase 3 exports from `python -m scripts.analyze_studies` |
| `outputs/rag/` | RAG documents from `python -m scripts.rag_prepare` |
| `outputs/documents/` | Document inventory and downloaded PDFs, grouped by NCT ID |
| `outputs/archive/` | Superseded exports kept for reference, not used as script inputs |

Both downstream scripts read `outputs/scrape/roche_studies.json` by default.
Generated outputs are local and ignored by Git.

#### `roche_studies.json`
An array of study objects, including protocol, results, document and
derived sections when returned by the API. Public contact metadata is retained.
Each valid `largeDocs` entry includes a generated CDN `url` alongside its original
filename. The scraper does not download or verify linked files. Re-run the scraper
to refresh existing JSON, JSON Lines, and CSV exports. Re-run the analysis and RAG
scripts to refresh their outputs; they can also derive links from older saved JSON.

#### `roche_studies.csv`
One row per study with a fixed set of columns for identity, status, dates,
design, enrollment, sponsors, conditions, intervention names, FDA oversight,
results availability, and site summaries. Dates are plain API date strings
alongside `Primary_Completion_Date_Type`; import dates as Text in Excel to
preserve partial dates such as `2024-01`.

The CSV exposes every field in the current API schema for these two modules:

| API module | CSV columns |
| --- | --- |
| `conditionsModule` | `Conditions`, `Condition_Keywords` |
| `eligibilityModule` | `Eligibility_Criteria`, `Eligibility_Healthy_Volunteers`, `Eligibility_Sex`, `Eligibility_Gender_Based`, `Eligibility_Gender_Description`, `Eligibility_Minimum_Age`, `Eligibility_Maximum_Age`, `Eligibility_Standard_Ages`, `Eligibility_Study_Population`, `Eligibility_Sampling_Method` |

If the API omits a whole module, CSV export warns with the study's NCT ID,
keeps the row, and leaves the module's columns blank. Fields the API does not
provide within a present module are blank, distinct from an explicit `False`.
Inclusion and exclusion text is put on one line for Excel; read the original
modules under `study.protocolSection` in JSON Lines for exact text and arrays.

The CSV uses UTF-8 with a BOM (read with `encoding="utf-8-sig"` in Python).
Missing values are blank; list summaries are semicolon-separated display text.
Text is kept on one line, formula-like text is prefixed with an apostrophe, and
any summary value too long for Excel is replaced with a pointer to the full record.

#### `roche_studies.jsonl`
Each line is `{"NCT_ID":"NCT…","study":{...}}`. Join to the CSV using `NCT_ID`
and read `study` for the original API paths, without the old CSV's `api.` prefix.
The `study` object preserves full eligibility text, intervention
details and reported doses, protocol outcomes, posted results and adverse events,
participant flow, baseline measures, document metadata, MeSH terms, secondary
IDs, references, locations, and officials whenever the API supplies them. The
only added field is the CDN `url` on valid document entries.

```python
import csv
import json

with open("outputs/scrape/roche_studies.csv", encoding="utf-8-sig", newline="") as file:
    completed = {row["NCT_ID"] for row in csv.DictReader(file)
                 if row["Overall_Status"] == "COMPLETED"}

with open("outputs/scrape/roche_studies.jsonl", encoding="utf-8") as file:
    for line in file:
        record = json.loads(line)
        if record["NCT_ID"] in completed:
            protocol = record["study"]["protocolSection"]
            eligibility = protocol.get("eligibilityModule", {})
            print(record["NCT_ID"], eligibility.get("eligibilityCriteria", ""))
```

#### `roche_studies_summary.txt`
Statistical summary including:
- Total studies found
- Status distribution (RECRUITING, COMPLETED, etc.)
- Study type distribution
- Trial phase distribution
- Enrollment statistics
- Number of studies with posted results

## API Implementation Details

### Query Syntax

The scraper uses **Essie expression syntax** for the `query.spons` parameter. This allows complex boolean queries:

```
Example: "Roche OR Genentech OR Chugai"
```

This searches the sponsor and collaborator fields for any of these organization names.

### Pagination

The API implements cursor-based pagination:

1. **First Request**: No `pageToken` parameter, `countTotal=true`
   - Returns `totalCount` for all matching studies
   - Returns `nextPageToken` if more pages available

2. **Subsequent Requests**: Include `pageToken` from previous response
   - Continue paginating until no `nextPageToken` is returned
   - Last page will not contain `nextPageToken`

**Example Flow:**
```
Request 1: ?query.spons=Roche&pageSize=1000&countTotal=true
  Response: { studies: [...], totalCount: 500, nextPageToken: "abc123" }

Request 2: ?query.spons=Roche&pageSize=1000&pageToken=abc123
  Response: { studies: [...] }  # No nextPageToken = last page
```

### Rate Limiting

The scraper implements a 0.5-second delay between requests to be respectful to the API. This can be adjusted in the `scrape_all_studies()` method:

```python
time.sleep(0.5)  # Adjust this value as needed
```

### Fields Selection

The scraper intentionally omits `fields`, so `/studies` returns all available study
fields rather than a selected subset. With the same Markdown setting, sampled
Roche records from `/studies` matched `/studies/{nctId}` exactly; the scraper does
not make a redundant detail request for each study.

## Advanced Usage

### Programmatic Integration

```python
from scripts.roche_studies_scraper import RocheStudiesScraper

# Initialize scraper
scraper = RocheStudiesScraper(output_dir="./results")

# Scrape all studies
studies = scraper.scrape_all_studies()

# Access results programmatically
for study in studies:
    details = scraper.extract_study_details(study)
    print(f"{details['NCT_ID']}: {details['Brief_Title']}")

# Save in custom format or location
scraper.save_to_json("my_studies.json")
scraper.save_to_jsonl("my_studies.jsonl")
scraper.save_to_csv("my_studies.csv")
```

### Customizing Search

To search for different sponsors or modify the search:

```python
scraper = RocheStudiesScraper()

# Modify the sponsor query
custom_query = "Novartis OR Pfizer OR Merck"

# Scrape with custom query
studies = []
page_token = None
while True:
    response = scraper.fetch_studies_page(
        page_token=page_token,
        query_spons=custom_query
    )
    if not response or "studies" not in response:
        break
    studies.extend(response["studies"])
    page_token = response.get("nextPageToken")
    if not page_token:
        break
```

## API Limitations

Based on the OpenAPI specification:

1. **Page Size**: Maximum 1000 studies per page
2. **Request Timeout**: Configured at 30 seconds
3. **Response**: Last page will not contain `nextPageToken`
4. **A page may have empty studies array** if filtering results in gaps

## Error Handling

The scraper includes error handling for:
- Network connectivity issues
- Request timeouts
- Invalid API responses
- Failed pagination requests

Failed requests are logged in the summary report and in the `self.failed_requests` list.

## API Response Schema

### Study Object Structure

```
Study
├── protocolSection (required)
│   ├── identificationModule
│   │   ├── nctId (string)
│   │   ├── briefTitle (string)
│   │   ├── officialTitle (string)
│   │   └── ...
│   ├── statusModule
│   │   ├── overallStatus (string)
│   │   ├── statusVerifiedDate (string)
│   │   └── ...
│   ├── designModule
│   │   ├── studyType (string)
│   │   ├── phases (array)
│   │   └── ...
│   ├── enrollmentModule
│   │   ├── enrollmentCount (integer)
│   │   └── ...
│   └── sponsorCollaboratorsModule
│       ├── leadSponsor (object)
│       └── collaborators (array)
└── hasResults (boolean)
```

## Troubleshooting

### No Studies Found
- Verify sponsor names are spelled correctly
- Check that Roche/Genentech/etc. are listed as sponsors or collaborators in ClinicalTrials.gov
- Try testing a single company name in a browser first

### Slow Requests
- API may be under load; the scraper has built-in retry logic
- Increase `time.sleep()` delay if rate limiting occurs
- Reduce `pageSize` for faster requests

### Memory Issues with Large Results
- Large datasets may consume significant memory
- Consider processing pages individually instead of storing all in memory
- For very large datasets, use the JSON streaming approach

## References

- [ClinicalTrials.gov API Documentation](https://clinicaltrials.gov/data-api)
- [ClinicalTrials.gov Search Areas](https://clinicaltrials.gov/data-api/about-api/search-areas)
- [ClinicalTrials.gov Study Data Structure](https://clinicaltrials.gov/data-api/about-api/study-data-structure)
- [Essie Expression Syntax](https://clinicaltrials.gov/find-studies/constructing-complex-search-queries)
- OpenAPI 3.0.3 Specification: `ctg-oas-v2.yaml`

## License

This scraper is provided for educational and research purposes. Please refer to ClinicalTrials.gov terms of service regarding API usage.

## Support

For issues with the ClinicalTrials.gov API, refer to:
- ClinicalTrials.gov API Documentation
- ClinicalTrials.gov Help & Support

For issues with this scraper, review the code comments and error messages in [roche_studies_scraper.py](scripts/roche_studies_scraper.py).
Run the regression tests from the project root with `python -m unittest discover -s tests`.

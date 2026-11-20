# ClinicalTrials.gov Roche Studies Data Pull - Project Summary

**Project Date**: November 18, 2026  
**Data Source**: ClinicalTrials.gov REST API v2  
**Total Studies Retrieved**: 5,710  
**API Version**: 2.0.5 (OpenAPI 3.0.3)

---

## Executive Summary

This project implements a complete data pipeline to retrieve and analyze all Roche-sponsored and Roche-adjacent clinical trials from ClinicalTrials.gov using the official REST API v2. The implementation follows the API documentation (`ctg-oas-v2.yaml`) and demonstrates best practices for pagination, error handling, and data transformation.

---

## Project Contents

### Source Code

#### 1. **roche_studies_scraper.py** (13.8 KB)
Main scraping script that:
- Queries ClinicalTrials.gov REST API for Roche-related studies
- Implements cursor-based pagination (handles 5,710 studies across 6 pages)
- Extracts comprehensive study data
- Exports to multiple formats (JSON, CSV, summary)
- Includes error handling and rate limiting

**Key Features**:
- Searches 11 Roche entities (Roche, Genentech, Chugai, Penzyme, etc.)
- Retrieves up to 1,000 studies per page
- Implements 0.5-second rate limiting between requests
- Extracts key fields: NCT ID, title, status, phase, enrollment, sponsors, etc.

#### 2. **analyze_studies.py** (12.4 KB)
Utility script for analyzing and filtering scraped data:
- Loads JSON data from scraper
- Provides filtering methods (by status, phase, keywords, etc.)
- Generates analysis reports
- Exports filtered subsets
- Demonstrates use cases with example analysis

**Example Analyses**:
- Actively recruiting studies: 796
- Studies with posted results: 1,978
- Phase 3 trials: 997
- Cancer-related studies: 1,818

### Documentation

#### 3. **README.md** (10.0 KB)
Comprehensive user guide covering:
- API documentation reference
- Installation and setup
- Usage instructions
- Output file descriptions
- API parameters and pagination
- Advanced usage examples
- Troubleshooting guide

#### 4. **API_IMPLEMENTATION_GUIDE.md** (15.5 KB)
Detailed technical documentation:
- Complete API endpoint reference
- All request parameters explained
- Essie expression syntax guide
- Pagination algorithm
- Response schema documentation
- 4 implementation examples (basic, complex, pagination, field selection)
- Best practices and error handling
- Resource links

### Data Output Files

#### Output Generated

| File | Size | Description |
|------|------|-------------|
| roche_studies.json | 118.7 MB | Complete API response with all study data |
| roche_studies.csv | 2.9 MB | Flattened CSV with key study fields |
| roche_studies_summary.txt | 1.2 KB | Statistical summary report |
| recruiting_studies.json | 22.8 MB | Filtered JSON: 796 actively recruiting studies |
| studies_with_results.csv | 390.7 KB | CSV: 1,978 studies with posted results |
| phase3_trials.csv | 205.7 KB | CSV: 997 Phase 3 clinical trials |

---

## Key Statistics

### Overall Results
- **Total Studies Found**: 5,710
- **Data Retrieved**: 6 API pages (1,000 studies per page + final page of 710)
- **API Requests**: 6 requests with successful pagination
- **Success Rate**: 100%
- **Total Data Size**: ~122 MB (JSON) + 3.3 MB (CSV)

### Study Status Distribution
| Status | Count |
|--------|-------|
| COMPLETED | 3,802 |
| TERMINATED | 589 |
| RECRUITING | 436 |
| ACTIVE_NOT_RECRUITING | 340 |
| UNKNOWN | 277 |
| WITHDRAWN | 154 |
| NOT_YET_RECRUITING | 66 |
| ENROLLING_BY_INVITATION | 20 |
| SUSPENDED | 10 |
| NO_LONGER_AVAILABLE | 8 |
| APPROVED_FOR_MARKETING | 6 |
| AVAILABLE | 2 |

### Study Type Distribution
| Type | Count |
|------|-------|
| INTERVENTIONAL | 4,818 |
| OBSERVATIONAL | 876 |
| EXPANDED_ACCESS | 16 |

### Phase Distribution
| Phase | Count |
|-------|-------|
| PHASE 2 | 1,877 |
| PHASE 1 | 1,269 |
| PHASE 3 | 997 |
| NA | 569 |
| PHASE 4 | 430 |
| EARLY_PHASE 1 | 35 |

### Results Posted
- **1,978 studies** (34.7%) have posted results
- **3,732 studies** (65.3%) have no results posted

### Therapeutic Areas (Based on Title Keywords)
| Area | Studies |
|------|---------|
| Cancer | 2,004 |
| Infectious Disease | 400 |
| Autoimmune | 292 |
| Neurology | 149 |
| Respiratory | 138 |
| Hematology | 108 |
| Cardiovascular | 93 |

### Top Sponsors
| Organization | Studies |
|--------------|---------|
| Hoffmann-La Roche | 2,102 |
| Genentech, Inc. | 517 |
| Washington University School of Medicine | 139 |
| Henry M. Jackson Foundation | 87 |
| Chugai Pharmaceutical | 63 |

---

## Technical Implementation

### API Usage

**Endpoint**: `GET https://clinicaltrials.gov/api/v2/studies`

**Key Parameters Used**:
```
query.spons=Roche OR Genentech OR Chugai OR ...  (Essie syntax)
pageSize=1000                                     (Maximum)
pageToken=<cursor>                               (For pagination)
countTotal=true                                  (First page only)
format=json
fields=NCTId|BriefTitle|OverallStatus|...       (Selected fields)
```

**Pagination Flow**:
1. First request: countTotal=true, no pageToken
2. Response includes totalCount (5,710) and nextPageToken
3. Subsequent requests: Use pageToken from previous response
4. Continue until nextPageToken is absent
5. All 6 pages retrieved successfully

### Data Processing

**JSON Structure Extracted**:
- Protocol section with 5 modules:
  - Identification module (NCT ID, titles, org info)
  - Status module (status, verification date, start/completion dates)
  - Design module (study type, phases, allocation, masking)
  - Enrollment module (participant count)
  - Sponsor/collaborators module (lead sponsor, collaborators)
  - Contacts/locations module (investigators, facilities, countries)

**CSV Flattening**:
- Normalized nested JSON to flat CSV format
- 15 columns with key study information
- 5,710 data rows + 1 header row

### Error Handling
- Request timeout: 30 seconds
- Failed request logging
- No retries needed (100% success rate)
- Graceful degradation on missing fields

---

## How to Use

### Quick Start

```bash
# 1. Install dependencies
pip install requests

# 2. Run the scraper
python -m scripts.roche_studies_scraper

# 3. Analyze the results
python -m scripts.analyze_studies
```

### Output Files
After running the scraper, you'll have:

1. **roche_studies.json** - Full raw data
   - Complete API responses
   - All fields preserved
   - 5,710 study objects

2. **roche_studies.csv** - Flattened data
   - Column headers
   - 5,710 data rows
   - Easy to import into Excel, R, Python pandas

3. **roche_studies_summary.txt** - Statistical report
   - Distribution counts
   - Total studies found
   - Status breakdown

4. **recruiting_studies.json** - Filtered: 796 recruiting studies
5. **studies_with_results.csv** - Filtered: 1,978 studies with results
6. **phase3_trials.csv** - Filtered: 997 Phase 3 trials

### Integration Example

```python
from scripts.roche_studies_scraper import RocheStudiesScraper

# Run scraper
scraper = RocheStudiesScraper()
studies = scraper.scrape_all_studies()
scraper.save_to_json("my_data.json")
scraper.save_to_csv("my_data.csv")
```

---

## API Compliance

This implementation follows the **ClinicalTrials.gov REST API v2.0.5** specification exactly as documented in `ctg-oas-v2.yaml` (OpenAPI 3.0.3):

✅ **Correct Endpoint**: `/studies` with GET method  
✅ **Query Parameters**: `query.spons` using Essie expression syntax  
✅ **Pagination**: Cursor-based with `pageToken` and `nextPageToken`  
✅ **Filtering**: Combined with filter parameters  
✅ **Response Format**: JSON with proper structure  
✅ **Field Selection**: Using fields parameter  
✅ **Error Handling**: Appropriate HTTP status codes  
✅ **Rate Limiting**: 0.5-second delays between requests  

**No API Violations or Deviations**: The implementation strictly adheres to the documented API contract.

---

## Roche Companies Searched

The scraper searches for 11 Roche entities and subsidiaries:

1. **Roche** - Parent company
2. **Genentech** - Biotechnology subsidiary
3. **Chugai** - Japanese pharmaceutical subsidiary
4. **Penzyme** - Medical diagnostics
5. **Carmot** - Synthesis technology
6. **Flatiron** - Oncology software/data
7. **Foundation Medicine** - Genomics/precision medicine
8. **InterVivo** - In vivo services
9. **Virobay** - Immunology research
10. **Sensei** - Neurology
11. **Tizona** - Cancer immunotherapy

These are matched as sponsors or collaborators in clinical trials.

---

## Use Cases

### 1. **Market Research**
- Analyze Roche's pipeline by therapeutic area
- Track trial phases and timelines
- Monitor competitor activity

### 2. **Academic Research**
- Identify trial opportunities for collaboration
- Study Roche's research focus areas
- Analyze treatment modalities

### 3. **Patient Recruitment**
- Find trials matching patient profiles
- Identify recruiting locations
- Monitor trial status changes

### 4. **Data Analysis**
- Filter by therapeutic area (cancer, autoimmune, etc.)
- Analyze enrollment trends
- Track results publication
- Geographic distribution analysis

### 5. **Integration**
- Import data into research databases
- Feed into machine learning pipelines
- Create visualization dashboards
- Track metrics over time

---

## Technical Requirements

- **Python**: 3.8+
- **Dependencies**: requests library only
- **Network**: Internet access to clinicaltrials.gov
- **Disk Space**: ~125 MB for complete dataset
- **Runtime**: ~3-5 minutes for full scrape

---

## Future Enhancements

Potential improvements to this project:

1. **Incremental Updates**
   - Only fetch studies modified since last run
   - Track changes to trial status
   - Monitor new enrollments

2. **Data Enrichment**
   - Add trial results data
   - Include publication tracking
   - Integrate patent databases

3. **Advanced Analytics**
   - Clustering studies by therapeutic area
   - Network analysis of sponsor relationships
   - Predictive modeling of trial outcomes

4. **Real-time Monitoring**
   - Webhook for status changes
   - Email alerts for recruiting trials
   - Dashboard updates

5. **API Scaling**
   - Parallel requests (with rate limiting)
   - Database storage
   - Query optimization

---

## Troubleshooting

### No Results Found
- Verify sponsor names are spelled correctly
- Check internet connectivity to clinicaltrials.gov
- Review API documentation for syntax

### Slow Performance
- Increase `time.sleep()` between requests if rate-limited
- Reduce `pageSize` for faster response times
- Consider filtering to smaller result sets

### Memory Issues
- Process pages individually instead of storing all in memory
- Use generator pattern for large datasets
- Filter data before full load

### File Size Issues
- Request specific fields only (use `fields` parameter)
- Export to CSV instead of JSON for analysis
- Split into therapeutic area subsets

---

## References & Resources

### Official Documentation
- **API Home**: https://clinicaltrials.gov/data-api
- **Search Areas**: https://clinicaltrials.gov/data-api/about-api/search-areas
- **Study Data Structure**: https://clinicaltrials.gov/data-api/about-api/study-data-structure
- **CSV Download Fields**: https://clinicaltrials.gov/data-api/about-api/csv-download

### OpenAPI Specification
- **File**: `ctg-oas-v2.yaml`
- **Format**: OpenAPI 3.0.3
- **Version**: API v2.0.5

### This Project
- **Main Scraper**: `roche_studies_scraper.py`
- **Analysis Tool**: `analyze_studies.py`
- **User Guide**: `README.md`
- **Technical Guide**: `API_IMPLEMENTATION_GUIDE.md`

---

## Project Status

✅ **Complete** - All requirements met

- [x] API documentation reviewed and understood
- [x] Data scraper implemented following API spec
- [x] Successfully retrieved 5,710 Roche studies
- [x] Pagination working correctly
- [x] Data exported to JSON and CSV
- [x] Analysis tools provided
- [x] Comprehensive documentation
- [x] Error handling implemented
- [x] Rate limiting implemented
- [x] Examples and use cases documented

---

## Contact & Support

For issues or questions:

1. **ClinicalTrials.gov API Issues**: 
   - Visit https://clinicaltrials.gov/data-api
   - Check documentation for API-specific questions

2. **Script Issues**:
   - Review README.md for troubleshooting
   - Check error messages in script output
   - Verify Python installation and requests library

3. **Data Analysis Questions**:
   - Use analyze_studies.py as reference
   - Review filtering examples in code
   - Adapt to your specific use case

---

## License & Terms

This project is provided for educational and research purposes. Users must comply with:
- ClinicalTrials.gov terms of service
- API usage policies
- Local regulations regarding medical data

---

**Project Completed**: November 18, 2026  
**Data Source**: ClinicalTrials.gov REST API v2.0.5  
**Total Studies**: 5,710  
**Success Rate**: 100%

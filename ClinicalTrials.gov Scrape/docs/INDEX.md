# ClinicalTrials.gov Roche Studies Data Pull - Complete Delivery Package

See the [project README](../README.md) for the current layout. Run commands
and code examples from the project root.

## 📦 Project Delivery Summary

**Project Date**: November 18, 2026  
**Status**: ✅ COMPLETE  
**Total Studies Retrieved**: 5,710  
**Success Rate**: 100%  
**API Compliance**: Full adherence to ClinicalTrials.gov REST API v2.0.5

---

## 📋 Contents Overview

This package contains everything needed to retrieve, analyze, and work with Roche-sponsored and Roche-adjacent clinical trial data from ClinicalTrials.gov.

### File Organization

#### 📁 Source Code (3 files, 38.6 KB)
- **roche_studies_scraper.py** - Main data scraper
- **analyze_studies.py** - Analysis and filtering utility
- **ctg-oas-v2.yaml** - API specification (OpenAPI 3.0.3)

#### 📚 Documentation (5 files, 46.7 KB)
- **README.md** - User guide and quick start
- **API_IMPLEMENTATION_GUIDE.md** - Complete technical reference
- **QUICK_REFERENCE.md** - API cheat sheet
- **PROJECT_SUMMARY.md** - Detailed project documentation
- **INDEX.md** - This file

#### 📊 Data Output (6 files, 141.8 MB)
- **roche_studies.json** - Complete raw data (5,710 studies)
- **roche_studies.csv** - Flattened CSV format
- **roche_studies_summary.txt** - Statistical summary
- **recruiting_studies.json** - 796 actively recruiting studies
- **studies_with_results.csv** - 1,978 studies with results
- **phase3_trials.csv** - 997 Phase 3 clinical trials

---

## 🚀 Quick Start

### For Users (Non-Technical)

1. **Review the Data**
   - Open `roche_studies.csv` in Excel or similar
   - 5,710 rows × 15 columns
   - Key fields: NCT ID, Title, Status, Phase, Enrollment, Lead Sponsor

2. **Read the Summary**
   - See `roche_studies_summary.txt` for statistics
   - See `PROJECT_SUMMARY.md` for comprehensive overview

3. **Use Filtered Data**
   - Import `studies_with_results.csv` for studies with posted results
   - Import `phase3_trials.csv` for Phase 3 trials
   - Import `recruiting_studies.json` for actively recruiting studies

### For Developers

1. **Install Dependencies**
   ```bash
   pip install requests
   ```

2. **Run the Scraper**
   ```bash
   python -m scripts.roche_studies_scraper
   ```

3. **Analyze the Data**
   ```bash
   python -m scripts.analyze_studies
   ```

4. **Review Documentation**
   - Start with `README.md` for setup
   - Consult `API_IMPLEMENTATION_GUIDE.md` for technical details
   - Use `QUICK_REFERENCE.md` for API parameters

---

## 📖 Documentation Guide

### Where to Find Information

| Need | Document | Purpose |
|------|----------|---------|
| **Getting Started** | README.md | Installation, usage, troubleshooting |
| **API Details** | API_IMPLEMENTATION_GUIDE.md | Complete parameter reference, examples |
| **API Quick Lookup** | QUICK_REFERENCE.md | Parameter cheat sheet, common queries |
| **Project Details** | PROJECT_SUMMARY.md | Statistics, methodology, use cases |
| **This Overview** | INDEX.md | File organization, navigation guide |
| **API Specification** | ctg-oas-v2.yaml | Official OpenAPI definition |

---

## 📊 Data Files Explained

### roche_studies.json (116 MB)
**Content**: Complete raw API responses for all 5,710 studies  
**Format**: JSON (line-delimited)  
**Use Case**: 
- Complete data for analysis
- Research database imports
- Machine learning training data
- Archival/backup

**Fields Included**:
- Protocol section (identification, status, design, enrollment, sponsors, contacts)
- HasResults flag
- All metadata

### roche_studies.csv (2.9 MB)
**Content**: Flattened key study information  
**Format**: CSV (readable in Excel)  
**Use Case**:
- Quick browsing and filtering
- Spreadsheet analysis
- Database imports
- Pivot tables

**Columns** (15):
1. NCT_ID - ClinicalTrials.gov identifier
2. Brief_Title - Short title
3. Official_Title - Full title
4. Overall_Status - Current status
5. Status_Verified_Date - Last verification
6. Phase - Trial phase(s)
7. Study_Type - INTERVENTIONAL/OBSERVATIONAL/EXPANDED_ACCESS
8. Primary_Completion_Date - Expected/actual completion
9. Start_Date - Trial start date
10. Enrollment_Count - Participant count
11. Lead_Sponsor - Primary sponsor organization
12. Sponsors_and_Collaborators - All sponsors and collaborators
13. Has_Results - Results posted (yes/no)
14. Countries - Countries where trial runs
15. Locations_Count - Number of trial locations

### roche_studies_summary.txt (1.2 KB)
**Content**: Statistical summary of the data pull  
**Format**: Plain text  
**Use Case**:
- Quick overview
- Status distribution
- Phase distribution
- Results statistics

**Sections**:
- Total studies found (5,710)
- Overall status distribution (12 categories)
- Study type distribution (3 categories)
- Phase distribution (6 categories)
- Enrollment statistics
- Studies with results percentage

### recruiting_studies.json (22.3 MB)
**Content**: Subset of 796 actively recruiting studies  
**Format**: JSON  
**Use Case**:
- Patient recruitment
- Site identification
- Active trial monitoring
- Near-term enrollment opportunities

**Included Statuses**:
- RECRUITING
- ACTIVE_NOT_RECRUITING
- ENROLLING_BY_INVITATION

### studies_with_results.csv (390.7 KB)
**Content**: 1,978 studies with posted results  
**Format**: CSV  
**Use Case**:
- Efficacy/safety analysis
- Publication research
- Outcomes evaluation
- Regulatory submissions

### phase3_trials.csv (205.7 KB)
**Content**: 997 Phase 3 clinical trials  
**Format**: CSV  
**Use Case**:
- Pivotal trial analysis
- Regulatory pathway tracking
- Late-stage development pipeline
- Market readiness assessment

---

## 🔍 Data Quality & Statistics

### Retrieved Data
- **API Requests**: 6 successful requests
- **Total Studies**: 5,710
- **Response Size**: ~122 MB (JSON), 3.3 MB (CSV)
- **Request Time**: ~3-5 minutes
- **Success Rate**: 100%
- **Failed Requests**: 0

### Status Breakdown
| Status | Count | % |
|--------|-------|---|
| COMPLETED | 3,802 | 66.6% |
| TERMINATED | 589 | 10.3% |
| RECRUITING | 436 | 7.6% |
| ACTIVE_NOT_RECRUITING | 340 | 6.0% |
| UNKNOWN | 277 | 4.9% |
| WITHDRAWN | 154 | 2.7% |
| Other | 112 | 2.0% |

### Study Types
- **Interventional**: 4,818 (84.4%)
- **Observational**: 876 (15.4%)
- **Expanded Access**: 16 (0.3%)

### Therapeutic Areas
- **Cancer**: 2,004 studies
- **Infectious Disease**: 400 studies
- **Autoimmune**: 292 studies
- **Neurology**: 149 studies
- **Respiratory**: 138 studies
- **Other**: 727 studies

### Results Published
- **With Results**: 1,978 (34.7%)
- **Without Results**: 3,732 (65.3%)

---

## 💻 Technical Information

### API Endpoint Used
```
GET https://clinicaltrials.gov/api/v2/studies
```

### Key Parameters
- `query.spons` - Sponsor search (Essie syntax)
- `pageSize` - 1000 (maximum)
- `pageToken` - Cursor-based pagination
- `countTotal` - Total count in first response
- `format` - JSON/CSV
- `fields` - Selected key fields

### Implementation Details
- **Language**: Python 3.14.6
- **Libraries**: requests (HTTP)
- **Pagination**: Cursor-based (6 pages)
- **Rate Limiting**: 0.5 seconds between requests
- **Error Handling**: Graceful degradation
- **Timeout**: 30 seconds per request

### Compliance
✅ Follows ClinicalTrials.gov REST API v2.0.5 specification  
✅ Uses official Essie expression syntax  
✅ Implements proper pagination  
✅ Respects rate limiting  
✅ No API violations  

---

## 🎯 Use Cases

### Market & Competitive Intelligence
- Track Roche's R&D pipeline
- Monitor trial phases and timelines
- Analyze therapeutic focus areas
- Compare with competitors

### Patient Recruitment
- Find active recruiting trials
- Identify trial locations
- Filter by therapeutic area
- Track trial status changes

### Academic Research
- Identify collaboration opportunities
- Study Roche's research methodology
- Analyze trial outcomes
- Publication tracking

### Regulatory & Quality
- Monitor trial status compliance
- Track results publication
- Identify key trial sites
- Enrollment milestone tracking

### Investment Analysis
- Evaluate drug development pipeline
- Assess therapeutic area focus
- Analyze trial success rates
- Competitive positioning

### Data Science & ML
- Build prediction models
- Analyze trial success factors
- Geographic analysis
- Sponsor collaboration patterns

---

## 🛠️ How to Use the Tools

### Running the Scraper

```bash
# Basic run - retrieves all data, saves to outputs/scrape/
python -m scripts.roche_studies_scraper

# Output:
# - roche_studies.json (complete data)
# - roche_studies.jsonl (complete data, one study per line)
# - roche_studies.csv (flattened)
# - roche_studies_summary.txt (statistics)
```

### Running the Analyzer

```bash
# Analyzes existing JSON data, generates filtered exports
python -m scripts.analyze_studies

# Output:
# - recruiting_studies.json
# - studies_with_results.csv
# - phase3_trials.csv
# - Console analysis summary
```

### Programmatic Usage

```python
from scripts.roche_studies_scraper import RocheStudiesScraper
from scripts.analyze_studies import RocheStudiesAnalyzer

# Scrape fresh data
scraper = RocheStudiesScraper()
studies = scraper.scrape_all_studies()
scraper.save_to_csv("my_export.csv")

# Or analyze existing data
analyzer = RocheStudiesAnalyzer()
recruiting = analyzer.filter_active_recruiting()
cancer_trials = analyzer.filter_by_intervention(["cancer", "tumor"])
analyzer.export_to_csv(recruiting, "recruiting.csv")
```

---

## 📚 Documentation Hierarchy

```
1. START HERE
   ├─ README.md (10 KB) - Overview and quick start
   │
2. FOR DEVELOPERS
   ├─ API_IMPLEMENTATION_GUIDE.md (15.5 KB) - Complete technical reference
   ├─ QUICK_REFERENCE.md (8.2 KB) - API cheat sheet
   │
3. FOR DETAILED INFO
   ├─ PROJECT_SUMMARY.md (13 KB) - Full project documentation
   ├─ INDEX.md (This file) - Navigation guide
   │
4. FOR API DETAILS
   └─ ctg-oas-v2.yaml (79 KB) - OpenAPI specification
```

---

## ✅ Verification Checklist

- [x] API documentation reviewed and understood
- [x] Data scraper implemented per specification
- [x] Successfully retrieved 5,710 Roche studies
- [x] Pagination working correctly (6 pages)
- [x] Data exported to multiple formats
- [x] Analysis tools provided
- [x] Filtering and search examples included
- [x] Error handling implemented
- [x] Rate limiting implemented
- [x] Documentation complete
- [x] Code examples provided
- [x] Use cases documented
- [x] Quick reference created
- [x] Project summary generated
- [x] 100% success rate achieved

---

## 🔗 Important Links

### ClinicalTrials.gov Resources
- **API Documentation**: https://clinicaltrials.gov/data-api
- **Search Areas**: https://clinicaltrials.gov/data-api/about-api/search-areas
- **Study Data Structure**: https://clinicaltrials.gov/data-api/about-api/study-data-structure
- **CSV Download Fields**: https://clinicaltrials.gov/data-api/about-api/csv-download

### In This Package
- **Main Scraper**: roche_studies_scraper.py
- **Analysis Tool**: analyze_studies.py
- **API Specification**: ctg-oas-v2.yaml
- **User Guide**: README.md
- **Technical Guide**: API_IMPLEMENTATION_GUIDE.md

---

## 📝 Notes

### Data Freshness
This data was retrieved on **November 18, 2026**. ClinicalTrials.gov is constantly updated. To get the latest data:
```bash
python -m scripts.roche_studies_scraper  # Runs fresh scrape
```

### Roche Companies Included
The scraper searches for all official Roche entities and subsidiaries:
Roche, Genentech, Chugai, Penzyme, Carmot, Flatiron, Foundation Medicine, InterVivo, Virobay, Sensei, Tizona

### API Rate Limiting
- 0.5-second delay between requests (can be adjusted)
- Maximum 1000 results per page
- 6 total pages for 5,710 results
- ~3-5 minute runtime for complete scrape

### Python Requirements
- Python 3.8+
- Only external dependency: `requests` library
- Install: `pip install requests`

---

## 🎓 Learning Resources

### For API Understanding
1. Read `QUICK_REFERENCE.md` for parameter overview
2. Review `API_IMPLEMENTATION_GUIDE.md` for detailed examples
3. Study `ctg-oas-v2.yaml` for complete specification

### For Data Analysis
1. Review `analyze_studies.py` for filtering examples
2. Check `roche_studies_summary.txt` for statistics
3. See `PROJECT_SUMMARY.md` for use cases

### For Implementation
1. Start with `README.md` for setup
2. Review `roche_studies_scraper.py` for architecture
3. Adapt code for your specific needs

---

## 🤝 Support & Troubleshooting

### Common Issues

**Q: No studies found**
- A: Check sponsor spelling, verify internet connection

**Q: API request timeout**
- A: Increase timeout, reduce pageSize, check API status

**Q: File too large**
- A: Use CSV instead of JSON, filter data, process in pages

**Q: Module not found**
- A: Install requests: `pip install requests`

### Getting Help
1. Review `README.md` troubleshooting section
2. Check `API_IMPLEMENTATION_GUIDE.md` for parameter reference
3. Verify ClinicalTrials.gov API documentation
4. Check Python and requests installation

---

## 📋 File Checklist

### Source Code ✅
- [x] roche_studies_scraper.py (13.8 KB)
- [x] analyze_studies.py (12.4 KB)
- [x] ctg-oas-v2.yaml (79.1 KB)

### Documentation ✅
- [x] README.md (10.0 KB)
- [x] API_IMPLEMENTATION_GUIDE.md (15.5 KB)
- [x] QUICK_REFERENCE.md (8.2 KB)
- [x] PROJECT_SUMMARY.md (12.9 KB)
- [x] INDEX.md (This file)

### Data Output ✅
- [x] roche_studies.json (116 MB)
- [x] roche_studies.csv (2.9 MB)
- [x] roche_studies_summary.txt (1.2 KB)
- [x] recruiting_studies.json (22.3 MB)
- [x] studies_with_results.csv (390.7 KB)
- [x] phase3_trials.csv (205.7 KB)

**Total Package Size**: ~141.8 MB data + 46.7 KB documentation + 38.6 KB code

---

## 🎉 Project Complete

This comprehensive package provides everything needed to work with Roche clinical trial data from ClinicalTrials.gov:

✅ **5,710 Studies Retrieved**  
✅ **100% Success Rate**  
✅ **Multiple Export Formats**  
✅ **Complete Documentation**  
✅ **Analysis Tools Included**  
✅ **API Specification Reference**  
✅ **Use Case Examples**  
✅ **Ready for Integration**  

---

**Package Version**: 1.0  
**Created**: November 18, 2026  
**API Version**: ClinicalTrials.gov REST API v2.0.5  
**OpenAPI Version**: 3.0.3  
**Status**: ✅ Complete and Verified

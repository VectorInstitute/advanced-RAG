# ClinicalTrials.gov REST API v2 - Quick Reference

## Base URL
```
https://clinicaltrials.gov/api/v2
```

## Main Endpoints

### Get Multiple Studies
```
GET /studies
```

### Get Single Study
```
GET /studies/{nctId}
```

---

## Query Parameters Quick Reference

### Response Format
```
?format=json              # Default, structured data
?format=csv               # Comma-separated values
```

### Pagination
```
?pageSize=100            # Studies per page (max 1000)
?pageToken=abc123        # Next page token from previous response
?countTotal=true         # Include total count (first page only)
```

### Search Parameters (Essie Syntax)

#### Sponsor Search
```
?query.spons=Roche
?query.spons=Roche OR Genentech
?query.spons=Roche AND cancer    # Both terms required
```

#### Condition Search
```
?query.cond=cancer
?query.cond=cancer OR leukemia
?query.cond=(head OR neck) AND pain
```

#### Lead Sponsor
```
?query.lead=Hoffmann-La Roche
?query.lead=Genentech
```

#### Intervention Search
```
?query.intr=vaccine
?query.intr=chemotherapy OR immunotherapy
```

#### General Terms
```
?query.term=AREA[LastUpdatePostDate]RANGE[2023-01-15,MAX]
```

### Filter Parameters

#### Filter by Status
```
?filter.overallStatus=RECRUITING
?filter.overallStatus=RECRUITING|ACTIVE_NOT_RECRUITING
```

**Available Statuses**:
- NOT_YET_RECRUITING
- RECRUITING
- ENROLLING_BY_INVITATION
- ACTIVE_NOT_RECRUITING
- COMPLETED
- SUSPENDED
- TERMINATED
- WITHDRAWN
- UNKNOWN
- AVAILABLE
- APPROVED_FOR_MARKETING
- NO_LONGER_AVAILABLE

#### Filter by NCT IDs
```
?filter.ids=NCT04852770|NCT01728545
```

#### Advanced Filter (Essie Syntax)
```
?filter.advanced=AREA[StartDate]2022
?filter.advanced=AREA[MinimumAge]RANGE[MIN,16 years]
```

### Field Selection
```
?fields=NCTId|BriefTitle|OverallStatus
?fields=ProtocolSection              # Full protocol
```

**Common Fields**:
- NCTId
- BriefTitle
- OfficialTitle
- OverallStatus
- Phase
- StudyType
- EnrollmentCount
- HasResults

### Sorting
```
?sort=LastUpdatePostDate:desc        # Sort by field, direction optional
?sort=EnrollmentCount:desc|NumArmGroups
?sort=@relevance:desc                # Sort by relevance to search
```

---

## Common Use Cases

### 1. Find All Roche Studies
```
GET /studies?query.spons=Roche&pageSize=1000
```

### 2. Find Recruiting Roche Studies
```
GET /studies?query.spons=Roche&filter.overallStatus=RECRUITING
```

### 3. Find Roche Cancer Trials
```
GET /studies?query.spons=Roche&query.cond=cancer&pageSize=100
```

### 4. Find Phase 3 Trials
```
GET /studies?query.spons=Roche&filter.advanced=AREA[Phases]PHASE3
```

### 5. Get Specific Studies
```
GET /studies?filter.ids=NCT04852770|NCT01728545
```

### 6. Download as CSV
```
GET /studies?query.spons=Roche&format=csv&pageSize=1000
```

---

## Response Structure

### JSON Response
```json
{
  "totalCount": 5710,
  "studies": [
    {
      "protocolSection": {
        "identificationModule": {
          "nctId": "NCT03540771",
          "briefTitle": "...",
          "officialTitle": "..."
        },
        "statusModule": {
          "overallStatus": "RECRUITING",
          "statusVerifiedDate": "2024-11-15"
        },
        "designModule": {
          "studyType": "INTERVENTIONAL",
          "phases": ["PHASE2", "PHASE3"]
        },
        "enrollmentModule": {
          "enrollmentCount": 500
        },
        "sponsorCollaboratorsModule": {
          "leadSponsor": {"name": "Hoffmann-La Roche"},
          "collaborators": [...]
        }
      },
      "hasResults": false
    }
  ],
  "nextPageToken": "abc123..."
}
```

---

## Pagination Example

```python
page_token = None
while True:
    params = {
        "query.spons": "Roche",
        "pageSize": 1000,
        "countTotal": "true" if page_token is None else "false"
    }
    if page_token:
        params["pageToken"] = page_token
    
    response = requests.get("https://clinicaltrials.gov/api/v2/studies", 
                           params=params).json()
    
    # Process studies
    for study in response.get("studies", []):
        print(study["protocolSection"]["identificationModule"]["nctId"])
    
    # Get next page
    page_token = response.get("nextPageToken")
    if not page_token:
        break
```

---

## Study Data Locations

### Key Fields in Response

**Study ID**
```
study["protocolSection"]["identificationModule"]["nctId"]
```

**Title**
```
study["protocolSection"]["identificationModule"]["briefTitle"]
study["protocolSection"]["identificationModule"]["officialTitle"]
```

**Status**
```
study["protocolSection"]["statusModule"]["overallStatus"]
study["protocolSection"]["statusModule"]["statusVerifiedDate"]
```

**Dates**
```
study["protocolSection"]["statusModule"]["startDateStruct"]["date"]
study["protocolSection"]["statusModule"]["primaryCompletionDateStruct"]["date"]
```

**Phase & Type**
```
study["protocolSection"]["designModule"]["phases"]          # Array
study["protocolSection"]["designModule"]["studyType"]       # String
```

**Enrollment**
```
study["protocolSection"]["enrollmentModule"]["enrollmentCount"]
```

**Sponsors**
```
study["protocolSection"]["sponsorCollaboratorsModule"]["leadSponsor"]["name"]
study["protocolSection"]["sponsorCollaboratorsModule"]["collaborators"]
```

**Has Results**
```
study["hasResults"]
```

---

## Essie Expression Operators

| Operator | Meaning | Example |
|----------|---------|---------|
| AND | Both required | `Roche AND cancer` |
| OR | Either term | `Roche OR Genentech` |
| NOT | Exclude term | `Roche NOT terminated` |
| () | Grouping | `(head OR neck) AND pain` |
| "" | Exact phrase | `"Hoffmann-La Roche"` |
| AREA[] | Field search | `AREA[LeadSponsorName]Roche` |
| RANGE[] | Range query | `AREA[StartDate]RANGE[2020,2024]` |

---

## Error Codes

| Code | Meaning | Action |
|------|---------|--------|
| 200 | Success | Process response |
| 400 | Bad Request | Check parameters |
| 404 | Not Found | Verify NCT ID |
| 500 | Server Error | Retry later |

---

## Rate Limiting Tips

- Add 0.5-1 second delays between requests
- Use maximum pageSize (1000) to minimize requests
- Select only needed fields
- Don't make parallel requests

---

## Roche Companies to Search

```
Roche
Genentech
Chugai
Penzyme
Carmot
Flatiron
Foundation Medicine
InterVivo
Virobay
Sensei
Tizona
```

**Combined Query**:
```
?query.spons=Roche OR Genentech OR Chugai OR Penzyme OR Carmot OR Flatiron OR 
           "Foundation Medicine" OR InterVivo OR Virobay OR Sensei OR Tizona
```

---

## Useful Resources

- **API Documentation**: https://clinicaltrials.gov/data-api
- **OpenAPI Spec**: [ctg-oas-v2.yaml](../ctg-oas-v2.yaml)
- **Search Areas**: https://clinicaltrials.gov/data-api/about-api/search-areas
- **Study Data Structure**: https://clinicaltrials.gov/data-api/about-api/study-data-structure

---

## Status Counts (from full Roche scrape)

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
| **TOTAL** | **5,710** |

---

## Study Type Counts

| Type | Count |
|------|-------|
| INTERVENTIONAL | 4,818 |
| OBSERVATIONAL | 876 |
| EXPANDED_ACCESS | 16 |
| **TOTAL** | **5,710** |

---

## Tips & Best Practices

1. ✅ Always check for `nextPageToken` to know when pagination is complete
2. ✅ Use field filtering to reduce response size for large datasets
3. ✅ Implement error handling and retry logic
4. ✅ Add rate limiting between requests
5. ✅ Validate NCT IDs before API calls
6. ✅ Use `countTotal=true` only on first page
7. ✅ Keep same parameters for all pages (except pageToken)
8. ✅ Handle null/missing values gracefully
9. ✅ Use CSV format for spreadsheet imports
10. ✅ Use JSON format for programmatic access

---

**Last Updated**: November 18, 2026  
**API Version**: 2.0.5  
**OpenAPI Version**: 3.0.3

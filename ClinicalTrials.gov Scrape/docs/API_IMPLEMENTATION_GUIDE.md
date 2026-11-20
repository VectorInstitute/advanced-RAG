# ClinicalTrials.gov REST API v2 - Implementation Guide

## Overview

This document provides a comprehensive guide to implementing the ClinicalTrials.gov REST API v2 for data retrieval, specifically for Roche-sponsored and Roche-adjacent clinical trials.

**API Base URL**: `https://clinicaltrials.gov/api/v2`

## Table of Contents

1. [API Endpoints](#api-endpoints)
2. [Request Parameters](#request-parameters)
3. [Search Syntax](#search-syntax)
4. [Pagination](#pagination)
5. [Response Format](#response-format)
6. [Implementation Examples](#implementation-examples)
7. [Best Practices](#best-practices)
8. [Error Handling](#error-handling)

---

## API Endpoints

### 1. Studies Endpoint (GET /studies)

Retrieves multiple clinical trial studies with filtering, searching, and pagination.

**URL**: `https://clinicaltrials.gov/api/v2/studies`

**Method**: GET

**Purpose**: Query multiple studies with complex search criteria

**Example Usage**:
```
GET https://clinicaltrials.gov/api/v2/studies?query.spons=Roche&pageSize=100&format=json
```

### 2. Single Study Endpoint (GET /studies/{nctId})

Retrieves a single clinical trial by NCT ID.

**URL**: `https://clinicaltrials.gov/api/v2/studies/{nctId}`

**Method**: GET

**Example Usage**:
```
GET https://clinicaltrials.gov/api/v2/studies/NCT04852770
```

---

## Request Parameters

### Core Parameters

#### `format`
**Type**: String  
**Values**: `json` (default), `csv`  
**Description**: Response format

**Example**:
```
?format=json
```

#### `pageSize`
**Type**: Integer  
**Default**: 10  
**Maximum**: 1000  
**Description**: Number of results per page

**Example**:
```
?pageSize=1000  # Request maximum results per page
```

#### `pageToken`
**Type**: String  
**Description**: Token for retrieving next page (from previous response)

**Example**:
```
?pageToken=ZVNj7o2Elu8o3lpyUMDy
```

#### `countTotal`
**Type**: Boolean  
**Default**: false  
**Description**: Include total count in response (only on first page)

**Example**:
```
?countTotal=true  # Include totalCount in response
```

### Search Parameters (Using Essie Expression Syntax)

The API uses **Essie expression syntax** for complex searches. This allows Boolean operators (AND, OR, NOT) and field-specific searches.

#### `query.spons` - Sponsor/Collaborator Search
**Type**: String (Essie expression)  
**Description**: Search in sponsor and collaborator fields

**Examples**:
```
?query.spons=Roche
?query.spons=Roche OR Genentech
?query.spons=Roche OR Genentech OR Chugai
```

#### `query.cond` - Condition/Disease Search
**Type**: String (Essie expression)  
**Description**: Search clinical conditions or diseases

**Examples**:
```
?query.cond=cancer
?query.cond=cancer OR leukemia
?query.cond=(head OR neck) AND pain
```

#### `query.term` - General Terms Search
**Type**: String (Essie expression)  
**Description**: Free-text search across general fields

**Examples**:
```
?query.term=AREA[LastUpdatePostDate]RANGE[2023-01-15,MAX]
```

#### `query.intr` - Intervention/Treatment Search
**Type**: String (Essie expression)  
**Description**: Search intervention or treatment terms

**Examples**:
```
?query.intr=vaccine
?query.intr=chemotherapy OR immunotherapy
```

#### `query.lead` - Lead Sponsor Search
**Type**: String (Essie expression)  
**Description**: Search specifically in lead sponsor field

**Examples**:
```
?query.lead=Hoffmann-La Roche
?query.lead=Genentech
```

### Filter Parameters

Filter parameters narrow results without affecting search ranking. Can be combined with search parameters.

#### `filter.overallStatus`
**Type**: Array (pipe-delimited)  
**Values**: `NOT_YET_RECRUITING`, `RECRUITING`, `ENROLLING_BY_INVITATION`, `ACTIVE_NOT_RECRUITING`, `COMPLETED`, `SUSPENDED`, `TERMINATED`, `WITHDRAWN`, `UNKNOWN`, `AVAILABLE`, `APPROVED_FOR_MARKETING`, `NO_LONGER_AVAILABLE`

**Examples**:
```
?filter.overallStatus=RECRUITING
?filter.overallStatus=RECRUITING|ENROLLING_BY_INVITATION
?filter.overallStatus=COMPLETED|TERMINATED
```

#### `filter.ids`
**Type**: Array (pipe-delimited)  
**Description**: Filter by specific NCT IDs

**Examples**:
```
?filter.ids=NCT04852770|NCT01728545|NCT02109302
```

#### `filter.advanced`
**Type**: String (Essie expression)  
**Description**: Advanced filtering using Essie syntax

**Examples**:
```
?filter.advanced=AREA[StartDate]2022
?filter.advanced=AREA[MinimumAge]RANGE[MIN,16 years] AND AREA[MaximumAge]RANGE[16 years,MAX]
```

### Field Selection

#### `fields`
**Type**: Array (pipe-delimited)  
**Description**: Specify which fields to return

**Common Fields**:
```
fields=NCTId
fields=NCTId|BriefTitle|OverallStatus
fields=ProtocolSection  # Include full protocol section
```

**All Available Fields Include**:
- NCTId
- BriefTitle
- OfficialTitle
- OverallStatus
- StatusVerifiedDate
- Phase
- StudyType
- PrimaryCompletionDate
- StartDate
- EnrollmentCount
- HasResults
- ProtocolSection (complete)

### Sorting

#### `sort`
**Type**: Array (pipe-delimited)  
**Description**: Sort results by field (date/numeric only)

**Syntax**: `fieldName[:asc|:desc]`

**Examples**:
```
?sort=LastUpdatePostDate:desc
?sort=EnrollmentCount:desc|NumArmGroups
?sort=@relevance:desc  # Sort by search relevance
```

**Default Directions**:
- Date fields: `desc`
- Numeric fields: `asc`
- @relevance: `desc`

---

## Search Syntax

### Essie Expression Syntax

The API uses Essie expressions for complex searches. Here are common patterns:

#### Boolean Operators
```
Roche AND cancer           # Both terms required
Roche OR Genentech         # Either term
Roche NOT terminated       # Include Roche, exclude terminated
```

#### Exact Phrases
```
"Hoffmann-La Roche"        # Exact phrase match
"clinical trial"
```

#### Field Searches
```
AREA[LeadSponsorName]Roche        # Search in specific area
AREA[OverallStatus]RECRUITING
```

#### Range Searches
```
AREA[StartDate]RANGE[2020,2024]   # Date range
AREA[MinimumAge]RANGE[MIN,18]     # Numeric range
```

---

## Pagination

The API uses cursor-based pagination for efficient data retrieval:

### Request 1: Get First Page
```
GET /studies?query.spons=Roche&pageSize=1000&countTotal=true&format=json
```

**Response**:
```json
{
  "totalCount": 5710,
  "studies": [
    { "protocolSection": {...}, "hasResults": false },
    { "protocolSection": {...}, "hasResults": true },
    ...
  ],
  "nextPageToken": "ZVNj7o2Elu8o3lpyUMDy"
}
```

### Request 2+: Get Next Pages
```
GET /studies?query.spons=Roche&pageSize=1000&pageToken=ZVNj7o2Elu8o3lpyUMDy&format=json
```

**Response** (last page):
```json
{
  "studies": [
    { "protocolSection": {...} },
    ...
  ]
  // No nextPageToken = last page reached
}
```

### Pagination Algorithm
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
    
    response = requests.get(url, params=params).json()
    process_studies(response["studies"])
    
    page_token = response.get("nextPageToken")
    if not page_token:
        break
```

---

## Response Format

### JSON Response Structure

```json
{
  "totalCount": 5710,
  "studies": [
    {
      "protocolSection": {
        "identificationModule": {
          "nctId": "NCT03540771",
          "briefTitle": "Study Title",
          "officialTitle": "Official Title",
          "orgStudyIdInfo": {
            "id": "INTERNAL-ID",
            "type": "OTHER"
          }
        },
        "statusModule": {
          "overallStatus": "RECRUITING",
          "statusVerifiedDate": "2024-11-15",
          "startDateStruct": {
            "date": "2023-08-16",
            "type": "ACTUAL"
          },
          "primaryCompletionDateStruct": {
            "date": "2029-01",
            "type": "ESTIMATED"
          },
          "completionDateStruct": {
            "date": "2030-12",
            "type": "ESTIMATED"
          },
          "lastUpdatePostDateStruct": {
            "date": "2024-11-15",
            "type": "ACTUAL"
          }
        },
        "designModule": {
          "studyType": "INTERVENTIONAL",
          "phases": ["PHASE2", "PHASE3"],
          "designInfo": {
            "allocation": "RANDOMIZED",
            "interventionModel": "PARALLEL",
            "primaryPurpose": "TREATMENT",
            "maskingInfo": {
              "masking": "DOUBLE",
              "whoMasked": ["PARTICIPANT", "CARE_PROVIDER"]
            }
          },
          "enrollmentInfo": {
            "enrollmentCount": 500,
            "enrollmentType": "ACTUAL"
          }
        },
        "enrollmentModule": {
          "enrollmentCount": 500
        },
        "sponsorCollaboratorsModule": {
          "leadSponsor": {
            "name": "Hoffmann-La Roche",
            "type": "SPONSOR"
          },
          "collaborators": [
            {
              "name": "Partner Organization",
              "type": "COLLABORATOR"
            }
          ]
        },
        "contactsLocationsModule": {
          "overallOfficials": [
            {
              "name": "Principal Investigator Name",
              "affiliation": "Institution",
              "roleTitle": "Principal Investigator"
            }
          ],
          "locations": [
            {
              "facility": "Hospital Name",
              "city": "City",
              "state": "State",
              "zip": "12345",
              "country": "United States"
            }
          ],
          "countries": ["United States", "Canada", "Germany"]
        }
      },
      "hasResults": false
    }
  ],
  "nextPageToken": "ZVNj7o2Elu8o3lpyUMDy"
}
```

### CSV Response Format

For CSV format (`format=csv`), the response includes:
- Header row with column names
- x-total-count: Header with total count (if countTotal=true)
- x-next-page-token: Header with next page token (if available)

---

## Implementation Examples

### Example 1: Basic Search (Python)

```python
import requests

# Simple search for Roche studies
url = "https://clinicaltrials.gov/api/v2/studies"
params = {
    "query.spons": "Roche",
    "format": "json",
    "pageSize": 100
}

response = requests.get(url, params=params)
data = response.json()

print(f"Found {data.get('totalCount', 'unknown')} studies")
for study in data.get("studies", []):
    nct_id = study["protocolSection"]["identificationModule"]["nctId"]
    title = study["protocolSection"]["identificationModule"]["briefTitle"]
    print(f"{nct_id}: {title}")
```

### Example 2: Complex Search with Filters

```python
# Search for active Roche cancer trials
params = {
    "query.spons": "Roche OR Genentech",
    "query.cond": "cancer",
    "filter.overallStatus": "RECRUITING|ACTIVE_NOT_RECRUITING",
    "format": "json",
    "pageSize": 100,
    "countTotal": "true"
}

response = requests.get(url, params=params)
data = response.json()

print(f"Found {data['totalCount']} active Roche cancer trials")
```

### Example 3: Pagination Loop

```python
# Retrieve all Roche studies
all_studies = []
page_token = None
page_num = 1

while True:
    params = {
        "query.spons": "Roche",
        "pageSize": 1000,
        "format": "json",
        "countTotal": "true" if page_num == 1 else "false"
    }
    
    if page_token:
        params["pageToken"] = page_token
    
    response = requests.get(url, params=params).json()
    
    if "studies" not in response:
        break
    
    all_studies.extend(response["studies"])
    print(f"Page {page_num}: {len(response['studies'])} studies")
    
    page_token = response.get("nextPageToken")
    if not page_token:
        break
    
    page_num += 1
    time.sleep(0.5)  # Rate limiting

print(f"Total: {len(all_studies)} studies")
```

### Example 4: Specific Fields Only

```python
# Request only essential fields to reduce response size
params = {
    "query.spons": "Roche",
    "fields": "NCTId|BriefTitle|OverallStatus|EnrollmentCount",
    "pageSize": 100,
    "format": "json"
}

response = requests.get(url, params=params).json()
```

---

## Best Practices

### 1. Rate Limiting
- Include delays between requests (0.5-1 second minimum)
- Respect API load and don't make parallel requests
- Use appropriate pageSize (1000 is maximum)

### 2. Field Selection
- Only request fields you need to reduce response size
- Use field filtering for large datasets
- Avoid unlimited fields for large pageSize values

### 3. Error Handling
```python
try:
    response = requests.get(url, params=params, timeout=30)
    response.raise_for_status()
    data = response.json()
except requests.exceptions.RequestException as e:
    print(f"API error: {e}")
    # Implement retry logic
```

### 4. Pagination
- Always check for nextPageToken to know when to stop
- Use the same parameters for all pages (except pageToken, pageSize, countTotal)
- countTotal should only be used on first page

### 5. Data Validation
- Validate NCT ID format: `^[Nn][Cc][Tt]0*[1-9]\d{0,7}$`
- Check for required fields before accessing nested values
- Handle missing or null values gracefully

---

## Error Handling

### Common Error Codes

**400 Bad Request**
- Invalid parameter format
- Malformed search syntax
- Invalid NCT ID format

**404 Not Found**
- Study not found
- Invalid endpoint

**500 Server Error**
- API server issue
- Try again with exponential backoff

### Error Response Example

```json
{
  "error": "Bad Request",
  "message": "Invalid query syntax"
}
```

### Retry Strategy

```python
import time

def fetch_with_retry(url, params, max_retries=3):
    for attempt in range(max_retries):
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff
                print(f"Attempt {attempt + 1} failed, retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                raise
```

---

## Resources

- **Official API Documentation**: https://clinicaltrials.gov/data-api
- **Search Areas**: https://clinicaltrials.gov/data-api/about-api/search-areas
- **Study Data Structure**: https://clinicaltrials.gov/data-api/about-api/study-data-structure
- **CSV Download Fields**: https://clinicaltrials.gov/data-api/about-api/csv-download
- **OpenAPI Specification**: [ctg-oas-v2.yaml](../ctg-oas-v2.yaml)

---

## Summary

The ClinicalTrials.gov REST API v2 provides comprehensive access to clinical trial data through:

1. **Flexible Search**: Essie expression syntax supports complex Boolean queries
2. **Efficient Pagination**: Cursor-based pagination for large datasets
3. **Multiple Formats**: JSON for programmatic access, CSV for spreadsheets
4. **Field Selection**: Request only needed fields to optimize bandwidth
5. **Rich Filtering**: Combine searches with filters for precise results

The implementation in this project demonstrates best practices for:
- Building pagination loops
- Handling rate limiting
- Error recovery
- Data transformation and analysis
- Exporting results in multiple formats

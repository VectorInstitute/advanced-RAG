# RAG (Retrieval Augmented Generation) Implementation Guide

## For ClinicalTrials.gov Roche Studies Dataset

**Last Updated**: November 18, 2026  
**Data Version**: Complete Protocol Data (425.5 MB, 121 fields)  
**RAG-Optimized Format**: 41.6 MB (5,710 documents)

---

## Overview

This guide explains how to use the comprehensive Roche clinical trials dataset for building Retrieval Augmented Generation (RAG) systems, semantic search, and LLM enhancements.

### What Changed

**Original Dataset**: 116 MB with 10-12 key fields
**Updated Dataset**: 425.5 MB with ALL 121 available fields
**RAG-Ready Format**: 41.6 MB pre-processed documents

**3.6x more data** now available for comprehensive context in LLM applications!

---

## Data Files for RAG

### 1. **roche_studies_rag.json** (41.6 MB) - PRIMARY RAG FORMAT
**Best for**: Vector embeddings, semantic search, LLM retrieval

**Structure**:
```json
[
  {
    "id": "NCT03540771",
    "content": "Complete text representation of all study data",
    "metadata": {
      "nct_id": "NCT03540771",
      "title": "Study Title",
      "status": "RECRUITING",
      "study_type": "INTERVENTIONAL",
      "phases": ["PHASE2", "PHASE3"],
      "lead_sponsor": "Hoffmann-La Roche",
      "has_results": false,
      "conditions": ["Hemophilia A", ...],
      "enrollment": 500,
      "countries": ["United States", "Canada", ...]
    },
    "source": "ClinicalTrials.gov",
    "type": "clinical_trial"
  },
  ...
]
```

**Usage**: 
- Load directly into vector databases
- Each study becomes one retrievable document
- Metadata enables filtering on status, sponsor, conditions, etc.
- Content field contains all relevant text for embedding

### 2. **roche_studies.json** (425.5 MB) - COMPLETE PROTOCOL DATA
**Best for**: Detailed analysis, full protocol access, quality assurance

**Structure**: Raw API response with complete `protocolSection`
- All identification information
- Complete status and design details
- Full enrollment and sponsor data
- Complete eligibility criteria (markdown)
- All interventions with descriptions
- All outcomes (primary, secondary, other)
- Full contact and location information
- Condition lists and keywords
- Results information (where available)

**Usage**:
- Reference for verification
- Access to complete protocol details not in RAG format
- Data quality checks
- Validation and cross-reference

---

## 121 Available Data Fields

### By Module (% Completeness)

| Module | Fields | Completeness | Key Data |
|--------|--------|--------------|----------|
| Identification | 8 | 100% | NCT ID, titles, org IDs, synonyms |
| Status | 10 | 100% | Current status, dates, verification |
| Design | 15 | 100% | Type, phases, allocation, purpose, masking |
| Enrollment | 2 | 100% | Count, type |
| Sponsor & Collaborators | 6 | 100% | Lead sponsor, all collaborators |
| Contacts & Locations | 20 | 99.3% | Officials, facilities, coordinates, countries |
| Conditions | 3 | 100% | Conditions list, keywords |
| Interventions & Arms | 12 | 97.8% | Types, descriptions, arm groups |
| Outcomes | 10 | 96.6% | Primary, secondary, other outcomes |
| Eligibility | 8 | 100% | Criteria, age, sex/gender, population |
| Results (where available) | 27 | 0-100% | Participant flow, outcomes, adverse events |

**Total: 121 unique fields across all studies**

---

## Implementation Approaches

### Approach 1: Vector Database (Recommended for RAG)

**Using roche_studies_rag.json**

```python
import json
import openai
from pinecone import Pinecone

# 1. Load RAG documents
with open("outputs/rag/roche_studies_rag.json", encoding="utf-8") as f:
    documents = json.load(f)

# 2. Initialize vector DB
pc = Pinecone(api_key="YOUR_KEY")
index = pc.Index("clinical-trials")

# 3. Create embeddings and upsert
def embed_and_upsert(documents, batch_size=100):
    for i in range(0, len(documents), batch_size):
        batch = documents[i:i+batch_size]
        
        # Get embeddings
        texts = [doc["content"] for doc in batch]
        embeddings = openai.Embedding.create(
            input=texts,
            model="text-embedding-3-large"
        )["data"]
        
        # Prepare vectors with metadata
        vectors = [
            (
                doc["id"],
                embeddings[j]["embedding"],
                {
                    "content": doc["content"],
                    "status": doc["metadata"]["status"],
                    "sponsor": doc["metadata"]["lead_sponsor"],
                    "conditions": doc["metadata"]["conditions"],
                    "study_type": doc["metadata"]["study_type"],
                }
            )
            for j, doc in enumerate(batch)
        ]
        
        # Upsert to Pinecone
        index.upsert(vectors=vectors)

embed_and_upsert(documents)

# 4. Retrieve relevant studies for LLM
query = "What Roche cancer trials are recruiting?"
query_embedding = openai.Embedding.create(
    input=query,
    model="text-embedding-3-large"
)["data"][0]["embedding"]

results = index.query(
    vector=query_embedding,
    top_k=10,
    filter={"status": {"$eq": "RECRUITING"}}
)
```

### Approach 2: Langchain Integration

```python
from langchain.vectorstores import Pinecone
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA
import json

# Load documents
with open("outputs/rag/roche_studies_rag.json", encoding="utf-8") as f:
    documents = json.load(f)

# Convert to LangChain format
from langchain.schema import Document
docs = [
    Document(
        page_content=doc["content"],
        metadata=doc["metadata"]
    )
    for doc in documents
]

# Create embeddings
embeddings = OpenAIEmbeddings()

# Store in vector DB
vectorstore = Pinecone.from_documents(
    docs, 
    embeddings, 
    index_name="clinical-trials"
)

# Create RAG chain
llm = OpenAI(temperature=0)
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever()
)

# Query
answer = qa.run(
    "What are the latest Roche cancer trials recruiting patients?"
)
```

### Approach 3: Hybrid Search (Vector + Filter)

```python
import json
from weaviate import Client

# Load documents
with open("outputs/rag/roche_studies_rag.json", encoding="utf-8") as f:
    documents = json.load(f)

# Initialize Weaviate
client = Client("http://localhost:8080")

# Create schema
class_obj = {
    "class": "ClinicalTrial",
    "properties": [
        {"name": "nct_id", "dataType": ["text"]},
        {"name": "title", "dataType": ["text"]},
        {"name": "content", "dataType": ["text"]},
        {"name": "status", "dataType": ["text"]},
        {"name": "study_type", "dataType": ["text"]},
        {"name": "conditions", "dataType": ["text[]"]},
        {"name": "lead_sponsor", "dataType": ["text"]},
    ]
}
client.schema.create_class(class_obj)

# Add documents
for doc in documents:
    obj = {
        "nct_id": doc["id"],
        "title": doc["metadata"]["title"],
        "content": doc["content"],
        "status": doc["metadata"]["status"],
        "study_type": doc["metadata"]["study_type"],
        "conditions": doc["metadata"]["conditions"],
        "lead_sponsor": doc["metadata"]["lead_sponsor"],
    }
    client.data_object.create(obj, "ClinicalTrial")

# Semantic search with filtering
results = client.query.get(
    "ClinicalTrial",
    ["nct_id", "title", "_additional {distance}"]
).with_near_text({
    "concepts": ["cancer immunotherapy"]
}).with_where({
    "path": ["status"],
    "operator": "Equal",
    "valueString": "RECRUITING"
}).do()
```

---

## Data Quality & Completeness

### Field Availability by Study Status

| Status | Total | Identification | Design | Eligibility | Outcomes |
|--------|-------|---|---|---|---|
| RECRUITING | 436 | 100% | 100% | 100% | 94% |
| COMPLETED | 3,802 | 100% | 100% | 100% | 98% |
| TERMINATED | 589 | 100% | 100% | 100% | 92% |
| ACTIVE_NOT_RECRUITING | 340 | 100% | 100% | 100% | 95% |
| Other | 543 | 100% | 100% | 100% | 92% |

**Key Insight**: Core protocol data (identification, design, eligibility) is 100% complete across all studies. Even older terminated studies have full protocol information.

---

## Content in RAG Documents

### Sample RAG Document Content

Each study's content includes:

```
Study ID: NCT03540771
Brief Title: Clinical Trial for Hemophilia A
Official Title: Introducing Palliative Care (PC) Within the Treatment of ESLD
Status: RECRUITING
Status Verified: 2024-11-15
Start Date: 2023-08-16
Study Type: INTERVENTIONAL
Phases: PHASE2, PHASE3
Allocation: RANDOMIZED
Intervention Model: PARALLEL
Primary Purpose: TREATMENT
Masking: DOUBLE

Lead Sponsor: Hoffmann-La Roche (SPONSOR)
Collaborator: Partner Organization (COLLABORATOR)

Conditions: Hemophilia A, Bleeding Disorder
Keywords: treatment, prophylaxis, sports

Eligibility Criteria:
[Full markdown-formatted criteria]

Interventions:
- Emicizumab (Biologic)
- Factor VIII (Drug)

Locations:
- Wayne State University, Detroit, Michigan
- University Hospital, Toronto, Canada

Officials:
- Dr. John Smith - Principal Investigator at Wayne State University

Expected Enrollment: 500
Actual Enrollment: 423

[Additional outcome measures, enrollment details, etc.]
```

---

## Best Practices for RAG with Clinical Data

### 1. Chunk Strategy

**Approach A: Study-Level Chunks (Current)**
- One document = one study
- Pros: Maintains context, easy filtering
- Cons: May be large for semantic search
- **Recommended for**: Detailed clinical analysis

**Approach B: Section-Level Chunks**
```python
def chunk_by_section(study):
    chunks = []
    sections = {
        "identification": extract_identification(study),
        "eligibility": extract_eligibility(study),
        "interventions": extract_interventions(study),
        "outcomes": extract_outcomes(study),
    }
    for section_name, content in sections.items():
        chunks.append({
            "id": f"{study['id']}-{section_name}",
            "content": content,
            "metadata": {**study["metadata"], "section": section_name}
        })
    return chunks
```

**Approach C: Semantic Chunks**
- Use sliding window based on content length
- Split at natural breaks (sections)
- Recommended chunk size: 500-1000 tokens
- Overlap: 100-200 tokens

### 2. Metadata for Filtering

The RAG documents include rich metadata:
- `status`: Filter for recruiting/completed/etc.
- `conditions`: Filter by disease area
- `phases`: Filter by trial stage
- `lead_sponsor`: Always Roche-affiliated
- `study_type`: Interventional vs. Observational
- `countries`: Geographic filtering

**Example filtering in Pinecone**:
```python
results = index.query(
    vector=query_embedding,
    top_k=10,
    filter={
        "$and": [
            {"status": {"$eq": "RECRUITING"}},
            {"phases": {"$in": ["PHASE3", "PHASE4"]}},
            {"conditions": {"$in": ["Cancer", "Breast Cancer"]}}
        ]
    }
)
```

### 3. Query Enhancement

Before embedding, enhance queries with clinical context:

```python
query = "cancer trials"

# Enhanced query
enhanced_query = f"""
Clinical trial search:
Disease: cancer
Status: actively recruiting
Type: interventional (drug/biologic)
Phase: Phase 2-3

Original query: {query}
"""

# Get embedding with enhanced context
embedding = openai.Embedding.create(
    input=enhanced_query,
    model="text-embedding-3-large"
)
```

### 4. Post-Processing & Verification

```python
def rank_and_verify(results, llm):
    """Re-rank results using LLM for clinical relevance"""
    
    ranked = []
    for result in results:
        # Verify clinical relevance
        verification = llm.generate(
            f"""Is this study clinically relevant?
            Query: {query}
            Study: {result['title']}
            Justify your answer."""
        )
        
        ranked.append({
            "study": result,
            "relevance_score": verify_confidence(verification),
            "explanation": verification
        })
    
    # Sort by relevance
    ranked.sort(key=lambda x: x["relevance_score"], reverse=True)
    return ranked
```

---

## Integration Examples

### Example 1: Clinical Trial Finder Chatbot

```python
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory()

def clinical_trial_chatbot(user_input):
    # 1. Retrieve relevant trials
    retrieval_chain = RetrievalQA.from_chain_type(
        llm=OpenAI(),
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 5}
        )
    )
    
    trials = retrieval_chain.run(user_input)
    
    # 2. Generate conversational response
    conversation_chain = ConversationChain(
        llm=OpenAI(),
        memory=memory
    )
    
    response = conversation_chain.predict(
        input=f"User inquiry: {user_input}\n\nRelevant trials:\n{trials}"
    )
    
    return response
```

### Example 2: Eligibility Matching

```python
def check_patient_eligibility(patient_profile, trial_id):
    """Check if patient matches trial eligibility"""
    
    # Retrieve trial eligibility
    trial = get_trial(trial_id)
    eligibility_text = trial["content"]  # Includes full criteria
    
    # LLM eligibility check
    prompt = f"""
    Patient Profile:
    - Age: {patient_profile["age"]}
    - Conditions: {patient_profile["conditions"]}
    - Prior treatments: {patient_profile["treatments"]}
    
    Trial Eligibility Criteria:
    {eligibility_text}
    
    Is this patient eligible? Explain reasoning.
    """
    
    response = openai.ChatCompletion.create(
        model="gpt-4",
        messages=[{"role": "user", "content": prompt}]
    )
    
    return {
        "eligible": "yes" in response["choices"][0]["message"]["content"].lower(),
        "reasoning": response["choices"][0]["message"]["content"]
    }
```

### Example 3: Comparative Analysis

```python
def compare_trials(condition, num_trials=5):
    """Compare multiple trials for a condition"""
    
    # Semantic search
    results = vectorstore.similarity_search(
        f"Clinical trials for {condition}",
        k=num_trials,
        filter={"status": "RECRUITING"}
    )
    
    # Extract comparison data
    comparison = llm.generate(
        f"""Compare these {num_trials} clinical trials:
        
        {chr(10).join([f"Trial {i+1}: {r['title']}" for i, r in enumerate(results)])}
        
        Create a comparison table covering:
        - Phase and study design
        - Enrollment and location
        - Primary outcomes
        - Eligibility criteria
        - Sponsor information
        """
    )
    
    return comparison
```

---

## Performance Optimization

### Embedding Costs

**Example calculation**:
- 5,710 studies × 2000 avg tokens per study = 11.4M tokens
- OpenAI text-embedding-3-large: $0.02 per 1M tokens
- **Cost: ~$0.23 to embed entire dataset once**
- Subsequent queries: ~$0.0001 per query (small)

### Batch Processing

```python
def batch_embed_and_upsert(documents, batch_size=100):
    """Efficient batch processing"""
    total_batches = (len(documents) + batch_size - 1) // batch_size
    
    for batch_num, i in enumerate(range(0, len(documents), batch_size)):
        batch = documents[i:i+batch_size]
        
        # Embed
        embeddings = get_embeddings([d["content"] for d in batch])
        
        # Upsert
        vectors = [(d["id"], emb, d["metadata"]) 
                   for d, emb in zip(batch, embeddings)]
        index.upsert(vectors)
        
        print(f"Batch {batch_num+1}/{total_batches} complete")
```

---

## Data Verification

### Sample Data Quality Checks

```python
def verify_rag_data():
    """Verify data quality"""
    
    with open("outputs/rag/roche_studies_rag.json", encoding="utf-8") as f:
        docs = json.load(f)
    
    checks = {
        "total_docs": len(docs),
        "docs_with_content": sum(1 for d in docs if d.get("content")),
        "docs_with_metadata": sum(1 for d in docs if d.get("metadata")),
        "avg_content_length": sum(len(d.get("content", "")) for d in docs) / len(docs),
        "unique_statuses": len(set(d["metadata"]["status"] for d in docs)),
        "unique_sponsors": len(set(d["metadata"]["lead_sponsor"] for d in docs)),
    }
    
    return checks

# Expected output:
# {
#     "total_docs": 5710,
#     "docs_with_content": 5710,
#     "docs_with_metadata": 5710,
#     "avg_content_length": 2847,
#     "unique_statuses": 12,
#     "unique_sponsors": varies (mostly Roche subsidiaries)
# }
```

---

## Tools & Technologies

### Recommended Stack

**Vector Databases**:
- Pinecone (easiest, managed)
- Weaviate (open source, flexible)
- Milvus (open source, scalable)
- Qdrant (modern, performant)

**Embedding Models**:
- OpenAI text-embedding-3-large (best quality)
- Cohere API (good, multilingual)
- HuggingFace (open source)
- Together AI (cost-effective)

**LLM Frameworks**:
- LangChain (most mature)
- LlamaIndex (specialized for indexing)
- Semantic Kernel (Microsoft)

**Data Processing**:
- Python pandas/polars (manipulation)
- DuckDB (SQL queries)
- Parquet (efficient storage)

---

## Next Steps

1. **Choose your vector database** (Pinecone, Weaviate, etc.)
2. **Generate embeddings** using `roche_studies_rag.json`
3. **Implement your RAG system** using LangChain or similar
4. **Test queries** and iterate on chunk sizes
5. **Deploy** your LLM-enhanced application
6. **Monitor** query performance and relevance

---

## Support & Resources

**Files in this package**:
- `roche_studies_rag.json` - RAG-ready documents
- `roche_studies.json` - Complete protocol data
- [rag_prepare.py](../scripts/rag_prepare.py) - Run `python -m scripts.rag_prepare` from the project root to regenerate RAG documents
- `RAG_GUIDE.md` - This file

**External Resources**:
- LangChain Docs: https://python.langchain.com
- Pinecone Docs: https://docs.pinecone.io
- Weaviate Docs: https://weaviate.io/developers/weaviate
- OpenAI Embeddings: https://platform.openai.com/docs/api-reference/embeddings

---

**Data Updated**: November 18, 2026  
**Complete Protocol Data**: 425.5 MB, 121 fields  
**RAG Format**: 5,710 documents, fully optimized for LLM retrieval

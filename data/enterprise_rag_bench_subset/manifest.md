---
source: https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench
license: MIT
seed: 42
embedder: BAAI/bge-small-en-v1.5
n_documents: 100
documents_by_role:
  random: 13
  hard_negative: 56
  gold: 31
documents_by_source:
  slack: 12
  jira: 16
  confluence: 12
  linear: 15
  github: 8
  google_drive: 12
  hubspot: 6
  gmail: 10
  fireflies: 9
n_questions: 24
questions_by_type:
  basic: 6
  semantic: 5
  intra_document_reasoning: 2
  project_related: 1
  constrained: 2
  conflicting_info: 2
  completeness: 1
  miscellaneous: 1
  info_not_found: 4
---

# Subset manifest

## Documents by role

| | count |
|---|---|
| hard_negative | 56 |
| gold | 31 |
| random | 13 |

## Documents by source

| | count |
|---|---|
| jira | 16 |
| linear | 15 |
| slack | 12 |
| confluence | 12 |
| google_drive | 12 |
| gmail | 10 |
| fireflies | 9 |
| github | 8 |
| hubspot | 6 |

## Questions by type

| | count |
|---|---|
| basic | 6 |
| semantic | 5 |
| info_not_found | 4 |
| intra_document_reasoning | 2 |
| constrained | 2 |
| conflicting_info | 2 |
| project_related | 1 |
| completeness | 1 |
| miscellaneous | 1 |

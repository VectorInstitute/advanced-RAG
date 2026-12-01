# Attribution for the results in this directory

`ingestion_summary.json` holds, for each filing, the number of pages with content,
tables, and ingestion failures. `table_retrieval_scores.json` holds retrieval
rates and table-cell attachment rates for two chunkings of the same filings.
`paired_retrieval.json` holds each question's first relevant rank under both
chunkings and the paired tests. `numeric_answers.json` and the files in
`records/` hold, for each question, reader, and context, the verdict, token
counts, context lengths, and chunk and page identifiers. No file carries
question text, reference answers, the numbers readers stated, or filing text,
and a filing appears only by the name FinanceBench gives it.

The figures derive from FinanceBench, whose Hugging Face dataset card gives its
licence as CC BY-NC 4.0, so they carry its attribution:

```text
FinanceBench: A New Benchmark for Financial Question Answering, Islam,
Kannappan, Kiela, Qian, Scherrer, and Vidgen, 2023, Patronus AI.
https://arxiv.org/abs/2311.11944
```

Changes made: the 84 filings the 150 questions cite were converted with Docling,
chunked into 1,200-character chunks two ways, and judged against the pages
FinanceBench's evidence entries name. Readers answered each question from
retrieved chunks, from the evidence pages, and with no context. Each stated
number was compared with the reference answer, and a judge model compared each
sentence answer with its reference. The PDFs and section folders are not
committed. See `../CORPUS.md`.

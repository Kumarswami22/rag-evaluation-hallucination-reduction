# Architecture

This document explains how the system is put together and why. For installation and usage, see the
[README](../README.md).

## Components

```mermaid
flowchart LR
    subgraph Ingestion
        F[PDF, DOCX, MD, TXT] --> P[Parse and normalise]
        P --> D[Deduplicate by content hash]
        D --> C[Chunk with page numbers]
        C --> E[Embed]
    end
    E --> V[(FAISS)]
    C --> B[(BM25)]

    Q[Question] --> R
    subgraph R[Retrieval]
        direction TB
        S[Vector search + keyword search] --> RRF[Weighted RRF]
        RRF --> X[Optional reranking]
    end
    V --> S
    B --> S
    R --> G[Answer with citations]
    G --> H[Hallucination check]
    H --> A[Response]

    H --> EV[Evaluation: labels, RAGAS, judge]
    EV --> EX[Experiments and reports]
```

| Package | Responsibility |
|---|---|
| `app/core` | Configuration, errors, logging, text utilities, wiring (`services.py`) |
| `app/ingestion` | Parsers, document registry, `KnowledgeBase` (documents plus their indexes) |
| `app/chunking` | Sentence-aware chunking with page attribution |
| `app/embeddings` | Google and local embedding providers |
| `app/retrieval` | FAISS and BM25 index, RRF, reranker, retriever |
| `app/generation` | Chat model client, prompts, RAG pipeline |
| `app/hallucination` | Deterministic grounding checks and the claim-level detector |
| `app/evaluation` | Dataset, label-based metrics, RAGAS, judge, diagnosis |
| `app/experiments` | Grid sweep, finalist evaluation, statistics, reports |
| `app/tracking` | LangSmith tracing, inactive unless enabled |
| `app/api` | FastAPI routes and background experiments |

## Decisions

### LlamaIndex where it helps, FAISS directly where control matters

LlamaIndex supplies the sentence splitter and the Gemini, Ollama and embedding clients. The index
uses FAISS directly, so that stable vector IDs, per-document deletion, consistency checks and
crash-safe files live in one small class shared with BM25.

### One index per chunking configuration and embedding model

Chunk size, overlap and embedding model determine an index's contents, so they form its key.
Experiments with other chunk sizes build their own indexes and never disturb the one that serves
queries. Adding a document embeds only that document. BM25 statistics depend on the whole
collection, so that part is recalculated in memory from stored chunks, which needs no model calls.

### Documents are chunked as a whole, not page by page

Splitting each page separately would cap chunks at page length and make chunk-size experiments on
PDFs meaningless. Each chunk records the page on which it starts.

### Two kinds of evidence for every claim

A language model that checks claims can be wrong, and so can string comparison. The detector
records both and combines them by fixed rules (`decide` in `app/hallucination/detector.py`):

| Situation | Verdict |
|---|---|
| The model says "contradicted" and its quote exists in a source | contradicted |
| A number, code or name in the claim appears in no source | unsupported, whatever the model says |
| The model says "supported" and its quote exists, or the deterministic check agrees | supported |
| The model says "unsupported", but a sentence matches almost word for word | supported |
| Anything else | unsupported |

The deterministic check finds the sentence that matches a claim best and requires every number,
product code and name of the claim to be there. A sum or difference of two numbers in the answer
counts as derived. `checks_agree` is false when the two methods disagree, which marks the claims
most worth a human look.

The model that splits an answer into claims can make mistakes too, so the code checks its work:

- A sentence with a number or code that no claim mentions is checked as a claim of its own.
- A claim that the answer does not contain is dropped.
- A very short answer, such as a bare name, is checked together with its question. A name alone is
  in the sources even if it belongs to another product.

Known limits:

- **False alarms.** The check does not convert units, and paraphrasing lowers word overlap. A
  derived number is not treated as invented, but the claim around it can still be rejected. In the
  benchmark, a correctly calculated revenue increase was flagged.
- **Missed errors.** A claim with the right words and numbers in the wrong relation can pass the
  deterministic check. If the model accepts it as well, it counts as supported.

### Metric families stay separate

Every metric name starts with its origin:

| Prefix | Source | Reproducible |
|---|---|---|
| `retrieval.` | Labelled evidence | yes |
| `answer.` | Labels and rules | yes, for a given answer |
| `hallucination.` | Rules and verifier model | partly |
| `ragas.` | RAGAS with the judge model | no |
| `judge.` | LLM-as-a-Judge | no |
| `cost.` | Measured | depends on the machine |

### Two-stage experiments

The grid holds 128 configurations. Generating and judging answers for all of them would need tens
of thousands of model calls, while most differences are already visible in retrieval. Stage 1
therefore scores every configuration against labelled evidence, without a language model. Stage 2
runs the complete evaluation for the baseline and the finalists.

Measures against fooling ourselves:

- **Selection on dev, reporting on test.** The winner of a large grid is partly lucky. Its score
  on the questions that selected it is too optimistic.
- **Paired comparison with intervals.** Both pipelines answer the same questions. A bootstrap
  interval shows whether a difference could be noise.
- **An objective with guardrails.** Faithfulness has less than half of the weight, and a candidate
  that loses too much relevance, correctness or retrieval quality is rejected. Otherwise a system
  that declines every question would win.
- **The baseline can win.** If the candidate does not hold up on test, the report recommends
  keeping the baseline.

### Resumable evaluation

Finished question evaluations are cached under a key that covers the configuration, models,
prompts, corpus and question. An interrupted experiment continues where it stopped. Results with
failed metrics are not cached, so they are retried.

### Requests with unknown fields are rejected

A misspelled field would otherwise be ignored, and the API would run something else. For
experiments, that could be the full grid with paid model calls.

## Security notes

- The API has no authentication. Docker Compose binds it to localhost. Put a gateway in front of it
  before exposing it.
- Document text is untrusted. Prompts tell the model to treat it as data, which reduces prompt
  injection but does not rule it out.
- Uploaded file names are reduced to their last component and files are stored under a hash.
- With `LANGSMITH_TRACING=true`, questions, excerpts and answers leave the machine. RAGAS telemetry
  is switched off.

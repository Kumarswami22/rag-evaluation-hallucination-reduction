# RAG Evaluation and Hallucination Reduction

A question-answering system over your own documents that checks its own answers, and a test bench
that measures whether a change to the retrieval pipeline really helps.

- **Answers with sources.** Every answer cites the passages it used, or says that the documents do
  not contain the answer.
- **Claim-by-claim checking.** Each claim is compared with the sources by fixed rules and by a
  model, and gets a verdict: supported, contradicted or unsupported.
- **Retrieval options.** Vector search (FAISS), keyword search (BM25), a weighted combination of
  both, and optional reranking.
- **Evaluation.** Label-based metrics, RAGAS and an LLM judge, always reported separately.
- **Experiments.** A grid of 128 configurations, selection and reporting on separate questions, and
  confidence intervals for every difference.

Built with Python, Gemini, LlamaIndex, FAISS, RAGAS, LangSmith and FastAPI. The design is explained
in [docs/architecture.md](docs/architecture.md).

## Project status

This is a working system, but it is not proven in production. What has and has not been tried:

| Part | Status |
|---|---|
| Unit and integration tests | 173 pass; models are replaced by fakes, so no key is needed |
| Ingestion, retrieval, answers, checks, judge, all endpoints | Run for real with local models |
| RAGAS | Two metrics in the benchmark; all six in a trial on one question |
| Gemini and Google embeddings | Tested only against a simulated server, never with a real key |
| LangSmith | Tested only with a fake client |
| Docker image | Written, never built |

## Results

Measured with local models, because no Gemini key was available: `bge-small-en-v1.5` for embeddings
and `qwen2.5:3b` for answers, checks and judging. **They say nothing about how Gemini performs.**

**Better retrieval is confirmed. Better answers are not, so the baseline remains the default.**

### Retrieval

The best configuration on the dev questions, compared with the baseline on 23 test questions that
played no part in the choice:

| Metric | Baseline: vector, 512 tokens, top 5 | Candidate: hybrid, 768 tokens, top 3 | Change | 95% interval of the change | Result |
|---|---|---|---|---|---|
| Context precision | 0.838 | 0.971 | +15.8% | +0.040 to +0.244 | better |
| Mean reciprocal rank | 0.848 | 0.978 | +15.4% | +0.043 to +0.239 | better |
| Context recall | 0.848 | 0.935 | +10.3% | 0.000 to +0.217 | no clear difference |
| Hit rate | 0.913 | 1.000 | +9.5% | 0.000 to +0.217 | no clear difference |
| Context size (tokens) | 2,943 | 2,456 | -16.5% | -598 to -375 | better |

![Retrieval quality by chunk size and top-k](reports/experiments/20261216-183301-3945cc/retrieval_sweep.png)

- Chunks of 768 tokens or more did better than smaller ones. An overlap of 10% or 20% made no
  difference.
- Keyword search alone came close to hybrid search. The corpus is full of product codes and
  follows templates, which suits it. Expect less from it on free-form text.
- Reranking did not help here, and takes about 5 seconds per query on a laptop CPU.

Source: [retrieval experiment](reports/experiments/20261216-183301-3945cc/report.md)

### Answers

The same two configurations on 12 test questions, two of each kind:

| Metric | Source | Baseline | Candidate |
|---|---|---|---|
| Required facts stated | labels | 0.500 | 0.500 |
| Right decision to answer or decline | labels | 0.667 | 0.583 |
| Claim faithfulness | rules and model | 0.933 | 0.933 |
| Answers with an unsupported claim | rules and model | 2 of 12 | 1 of 12 |
| RAGAS faithfulness | model | 1.000 | 1.000 |
| RAGAS answer relevancy | model | 0.532 | 0.431 |
| Judge, mean score | model | 0.700 | 0.750 |

None of these differences is statistically clear. The candidate was rejected because relevancy and
the decision to answer fell by more than the limits in `config/experiments.yaml` allow.

The whole difference comes from one question. The baseline named the wrong person as site manager;
the candidate declined to answer. Declining is arguably the lesser fault, but both are wrong.

Read these numbers with care:

- **The sample is tiny.** One question moves most scores by 8 to 10 points.
- **The small model is the bottleneck.** It wrongly declined every question with a false premise or
  partial evidence, even when the right passage was retrieved.
- **The same model wrote and judged the answers**, so model-based scores are only a rough guide.
- **One flagged answer is a false alarm.** Both pipelines correctly calculated a revenue increase
  of 5.4 million euros, and the checker did not accept it. The baseline therefore has one real
  hallucination and the candidate none.
- **The checker and prompt were corrected during development** after looking at real answers,
  including some to test questions. The corrections apply to both pipelines alike.

Source: [answer experiment](reports/experiments/20261216-222120-af6dd4/report.md)

## Setup

You need Python 3.12 or newer; development used 3.13.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # or requirements-dev.txt, to run the tests as well
cp .env.example .env                 # Windows: copy .env.example .env
```

### Option A: Gemini (default)

Set `GOOGLE_API_KEY` in `.env`. The defaults are `gemini-2.5-flash` and `gemini-embedding-001`.

Google [limits Gemini 2.5 models](https://ai.google.dev/gemini-api/docs/changelog?hl=en) to accounts
that used them before. If your key is refused, set `LLM_MODEL` to a newer Flash model. The system
reports the problem and never switches models by itself.

### Option B: local models, no key

Install [Ollama](https://ollama.com), run `ollama pull qwen2.5:3b`, and set in `.env`:

```bash
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:3b
LLM_TIMEOUT_SECONDS=600
REQUEST_TIMEOUT_SECONDS=900
EMBEDDING_PROVIDER=fastembed
EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
```

On a laptop without a GPU, an answer with its check takes one to several minutes.

### Start the service

```bash
uvicorn app.api.main:create_app --factory
```

Interactive documentation is at <http://localhost:8000/docs>. With Docker (not yet tested):
`docker compose up --build`.

The API has no authentication. Keep it on your own machine or put a gateway in front of it.

## Using the API

| Method and path | Purpose |
|---|---|
| `POST /documents/upload` | Add a PDF, DOCX, Markdown or text file |
| `POST /documents/ingest` | Index the documents that are new |
| `GET /documents` | List documents |
| `DELETE /documents/{document_id}` | Remove a document and its chunks |
| `POST /rag/query` | Ask a question |
| `POST /rag/evaluate` | Evaluate your own questions |
| `POST /rag/experiments/run` | Start an experiment in the background |
| `GET /rag/experiments` | List experiments |
| `GET /rag/experiments/{experiment_id}` | Progress and full results |
| `GET /health` | Status, models in use and configuration problems |

The responses below come from a real run with the local models, shortened.

**Upload and index**

```bash
curl -F "file=@datasets/documents/study-fs-03.pdf" localhost:8000/documents/upload
curl -X POST localhost:8000/documents/ingest
```

```json
{"documents_indexed": 4, "documents_skipped": 0, "chunks_added": 12, "total_chunks": 12, "duration_ms": 3511.9}
```

A file that is already known is not stored again: the response says `"duplicate": true`.

**Ask a question**

```bash
curl -X POST localhost:8000/rag/query -H "Content-Type: application/json" -d '{
  "question": "What was the data availability in field study FS-03?",
  "overrides": {"mode": "hybrid", "top_k": 2}
}'
```

```json
{
  "answer": "Data availability in FS-03 was 99.2 percent [1].",
  "abstained": false,
  "flagged": false,
  "citations": [
    {"marker": 1, "document_name": "study-fs-03.pdf", "page_number": 1, "text": "Field Study FS-03: Early Warning on the River…"}
  ],
  "hallucination": {
    "status": "grounded",
    "faithfulness_score": 1.0,
    "claims": [
      {
        "claim": "Data availability in FS-03 was 99.2 percent.",
        "verdict": "supported",
        "evidence": {"marker": 2, "document_name": "study-fs-03.pdf", "text": "Data availability in FS-03 was 99.2 percent."},
        "deterministic": {"token_coverage": 1.0, "missing_values": [], "invented_values": []},
        "model": {"verdict": "supported", "quote_verified": true},
        "checks_agree": true
      }
    ]
  }
}
```

`overrides` is optional. `flagged` means that the answer should not be trusted as it stands: it
declines to answer, cites a source that does not exist, or contains a claim that is not supported.

**A question the documents cannot answer**

```json
{
  "answer": "The provided documents do not contain enough information to answer this question.",
  "abstained": true,
  "flagged": true,
  "hallucination": {"status": "insufficient_evidence"}
}
```

**Evaluate your own question**

```bash
curl -X POST localhost:8000/rag/evaluate -H "Content-Type: application/json" -d '{
  "run_ragas": false,
  "samples": [{
    "id": "q1",
    "question": "What was the data availability in field study FS-03?",
    "ground_truth": "99.2 percent",
    "expected_documents": ["study-fs-03.pdf"],
    "key_facts": [["99.2 percent"]]
  }]
}'
```

The response holds every score for each question, a diagnosis of what went wrong, and averages:

```json
{"answer.key_fact_recall": 1.0, "answer.abstention_correct": 1.0, "hallucination.faithfulness": 1.0, "judge.mean_score": 1.0}
```

**Run a small experiment**

```bash
curl -X POST localhost:8000/rag/experiments/run -H "Content-Type: application/json" -d '{
  "grid": {"chunk_sizes": [512], "overlap_ratios": [0.1], "top_k": [3, 5],
           "strategies": [{"mode": "vector"}, {"mode": "bm25"}]},
  "answer_stage": {"enabled": false}
}'
```

```json
{"experiment_id": "20261216-224056-868730", "status": "running"}
```

Without a body, this starts the full experiment from `config/experiments.yaml`, which makes many
paid model calls. Errors have one form, for example with status 415:

```json
{"error": {"code": "unsupported_document_type", "message": "Unsupported file type for 'x.exe'. Use: .docx, .markdown, .md, .pdf, .txt", "request_id": "3c5e622ed1f5"}}
```

## Running experiments

```bash
python -m scripts.run_experiment --retrieval-only                # compare retrieval, no LLM
python -m scripts.run_experiment --per-category 2 --finalists 1  # small answer stage
python -m scripts.run_experiment                                 # everything
```

The full run makes a few thousand model calls by rough estimate, so start with a small one. An
interrupted experiment can be started again: finished questions are cached. Reports, charts and
tables are written to `reports/experiments/<id>/`.

How an experiment decides:

1. Every configuration is scored on how well it finds the labelled evidence.
2. The best ones on the **dev** questions answer them and are evaluated in full.
3. The winner and the baseline are compared on the **test** questions. The winner is recommended
   only if it scores higher overall and loses no more than the allowed amount on any guarded metric.

To serve another pipeline, set `ACTIVE_PIPELINE` to a name from `config/pipelines.yaml`, such as
`hybrid`, and call `POST /documents/ingest` again.

## Evaluation data

`datasets/documents` holds 50 documents (about 49,000 words) about a fictional instrument maker,
as PDF, DOCX, Markdown and text. They were written for this project, so a model cannot know the
answers from its training. `datasets/evaluation/qa_dataset.json` holds 50 questions:

| Kind | Questions | Tests |
|---|---|---|
| Factual | 12 | Simple lookups |
| Precise | 10 | Exact numbers and names |
| Multi-document | 8 | Combining sources |
| Incomplete evidence | 6 | Answering the known part only |
| Unanswerable | 8 | Declining |
| Misleading | 6 | Correcting a false premise |

With the development requirements installed, `python -m scripts.build_dataset` rebuilds both and
verifies that every quoted piece of evidence is in its document. To use your own data, set
`DATASET_DOCUMENTS_DIR` and `DATASET_PATH`.

## Configuration

| File | Contents |
|---|---|
| `.env` | Keys, models, timeouts; every option is in `.env.example` |
| `config/pipelines.yaml` | Named retrieval configurations |
| `config/experiments.yaml` | Grid, metrics, weights and limits |
| `config/pricing.yaml` | Your model prices; costs are reported as unknown until you fill it in |

Set `JUDGE_PROVIDER` and `JUDGE_MODEL` to a different model from the one that answers. That gives a
fairer judgement.

With `LANGSMITH_TRACING=true`, questions, document excerpts and answers are sent to LangSmith. It is
off by default.

## Development

```bash
pip install -r requirements-dev.txt
pytest
ruff check .
mypy
```

## Known limits

- The claim checker does not convert units, and can reject correct calculations and paraphrases.
- It can accept a sentence that uses the right words and numbers but connects them wrongly.
- Scanned PDFs are rejected, because there is no text recognition.
- Indexes have a single writer, so run one server process.
- The instruction to treat documents as data reduces prompt injection but cannot rule it out.

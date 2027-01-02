# ResearchIQ

![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![GitHub repository](https://img.shields.io/badge/GitHub-IdealAdarsh9%2FResearchIQ-181717?logo=github)](https://github.com/IdealAdarsh9/ResearchIQ)

**An intelligent document research and question-answering platform powered by Retrieval-Augmented Generation.**

ResearchIQ helps you find the passages that matter in your own PDF, DOCX and TXT
documents. It extracts and chunks text, indexes it for meaning and for exact words,
and answers questions from the retrieved passages, citing pages.

> **Status:** retrieval, cited answers and persistent conversations are implemented.
> This is a learning and portfolio project and is not ready for production
> deployment.

## Contents

- [Key features](#key-features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Environment variables](#environment-variables)
- [API](#api)
- [How retrieval works](#how-retrieval-works)
- [Database design](#database-design)
- [Testing](#testing)
- [Development workflow](#development-workflow)
- [Security](#security)
- [Roadmap](#roadmap)

## Key features

- Upload PDF, DOCX and TXT documents and extract their text, page by page for PDFs.
- Token-based chunking with overlap and page references.
- Gemini embeddings stored in PostgreSQL with pgvector.
- Semantic search, PostgreSQL full-text keyword matching, and hybrid search with
  Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking with Cohere.
- Token-budgeted context assembly with source attribution.
- Document ownership filtering on document and search endpoints.
- Async FastAPI application with async SQLAlchemy.
- Grounded question answering with Groq, with checked source citations.
- Persistent conversations with follow-up question rewriting.
- Query analysis and rule-based retrieval planning.
- Evidence evaluation with a bounded retrieval retry.
- Optional, metadata-only tracing with Langfuse.
- A basic Groq text-generation endpoint (no retrieval).

## Architecture

```mermaid
flowchart TD
    User([Client]) --> API[FastAPI]

    subgraph Ingestion
        API -->|upload| Files[(Local file storage)]
        Files --> Extract[Text extraction]
        Extract --> Chunk[Chunking]
        Chunk --> Embed[Embedding service]
    end

    Embed <--> Gemini[Gemini Embedding API]
    Extract --> DB[(PostgreSQL + pgvector)]
    Chunk --> DB
    Embed --> DB

    subgraph Retrieval
        API -->|query| Semantic[Semantic search]
        API -->|query| Keyword[Keyword search]
        Semantic --> RRF[Reciprocal Rank Fusion]
        Keyword --> RRF
        RRF --> Rerank[Reranking]
        Rerank --> Passages[Ranked passages]
        Passages --> Context[Context assembly]
        Context --> Answer[Grounded answer]
        History[(Chat history)] --> Rewrite[Follow-up rewrite]
        Rewrite --> Analyse[Query analysis] --> Plan[Retrieval planner]
        Context --> Evaluate[Evidence evaluation]
        Evaluate -->|insufficient, once| Plan
        Evaluate -->|sufficient| Answer
        Rewrite --> Semantic
        Rewrite --> Keyword
    end

    Semantic <--> Gemini
    Semantic --> DB
    Keyword --> DB
    Rerank <--> Cohere[Cohere Rerank API]
    Answer <--> Groq[Groq API]
    API -->|"/llm/generate"| Groq
```

Processing, chunking and embedding are separate requests, so each stage can be
inspected and retried. Routes stay thin; business logic lives in `services/`.

## Technology stack

| Technology | Role | Version constraint |
|---|---|---|
| Python | Language | 3.12+ |
| FastAPI, Uvicorn | HTTP API and server | `>=0.170.4`, `>=0.58.0` |
| PostgreSQL | Relational data and full-text search | 16 (Docker image) |
| pgvector | Vector storage and HNSW index | 0.8.7 (image), client `>=0.5.1` |
| SQLAlchemy, asyncpg | Async database access | `>=2.1.10`, `>=0.32.0` |
| Alembic | Schema migrations | `>=1.20.1` |
| Pydantic Settings | Configuration | `>=2.16.4` |
| pypdf, python-docx | Text extraction | `>=7.4.2`, `>=1.2.0` |
| tiktoken | Token counting (`cl100k_base`) | `>=0.14.0` |
| google-genai | Gemini embeddings (`gemini-embedding-2`, 768 dimensions) | `>=3.12.0` |
| httpx | Cohere Rerank calls (`rerank-v5.0-fast`) | `>=0.29.0` |
| groq | LLM answers (`openai/gpt-oss-20b`) | `>=1.7.0` |
| pytest, Ruff | Tests and linting | `>=9.2.0`, `>=0.17.8` |
| uv | Environments and dependencies | |

Exact resolved versions are in `uv.lock`.

## Project structure

```text
ResearchIQ/
├── src/researchiq/
│   ├── api/            # Routes, dependencies, error-to-HTTP mapping
│   │   └── routes/     # health, documents, search, llm
│   ├── core/           # Settings
│   ├── database/       # Engine, sessions, declarative base
│   ├── models/         # SQLAlchemy models
│   ├── schemas/        # Pydantic request and response models
│   ├── services/       # Extraction, chunking, embedding, retrieval, reranking
│   └── main.py         # FastAPI application
├── migrations/         # Alembic environment and versions
├── tests/              # pytest suite
├── docker-compose.yml  # PostgreSQL with pgvector
├── alembic.ini
├── pyproject.toml
├── uv.lock
└── .env.example
```

Uploaded files are written to `storage/documents/`, which is created at runtime and
ignored by Git.

## Getting started

### Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Docker with Compose (Docker Desktop on macOS and Windows)
- A Gemini API key, for embeddings and search
- A Cohere API key, only for reranked search
- A Groq API key, for `/rag/ask` and `/llm/generate`

The commands below are for macOS and Linux. On Windows use WSL2 or adapt them.

### Installation

```bash
git clone https://github.com/IdealAdarsh9/ResearchIQ.git
cd ResearchIQ
uv sync
cp .env.example .env          # then add your API keys to .env

docker compose up -d postgres
docker compose ps             # wait until the service is "healthy"
uv run alembic upgrade head
uv run uvicorn researchiq.main:app --reload
```

Open the interactive Swagger documentation at <http://127.0.0.1:8000/docs>.

The first chunking request downloads the tokenizer vocabulary, so it needs internet
access.

## Environment variables

Set these in `.env`. Never commit that file.

| Variable | Purpose | Default | Required |
|---|---|---|---|
| `DATABASE_URL` | Async PostgreSQL URL | none | Yes |
| `APP_NAME` | Application title | `ResearchIQ` | No |
| `ENVIRONMENT` | Only `development` allows the built-in user | `development` | No |
| `API_V1_PREFIX` | API path prefix | `/api/v1` | No |
| `LLM_PROVIDER` | LLM provider name (the code always uses Groq) | `groq` | No |
| `GROQ_API_KEY` | e.g. `your-groq-key` | none | For `/rag/ask` and `/llm/generate` |
| `GROQ_MODEL` | Groq model | `openai/gpt-oss-20b` | No |
| `EMBEDDING_PROVIDER` | Only `gemini` is supported | `gemini` | No |
| `EMBEDDING_API_KEY` | e.g. `your-gemini-key` | none | For embedding and search |
| `EMBEDDING_MODEL` | Embedding model | `gemini-embedding-2` | No |
| `EMBEDDING_DIMENSIONS` | Must be `768` | `768` | No |
| `EMBEDDING_BATCH_SIZE` | Chunks per request (1–100) | `20` | No |
| `EMBEDDING_MAX_RETRIES` | Retries (0–8) | `3` | No |
| `EMBEDDING_TIMEOUT_SECONDS` | Request timeout | `30` | No |
| `RRF_K` | RRF constant | `60` | No |
| `HYBRID_CANDIDATES` | Results each method contributes (50–500) | `50` | No |
| `RERANKER_PROVIDER` | Only `cohere` is supported | `cohere` | No |
| `RERANKER_API_KEY` | e.g. `your-cohere-key` | none | For reranked search |
| `RERANKER_MODEL` | e.g. `rerank-v5.0-pro` | `rerank-v5.0-fast` | No |
| `RERANKER_TIMEOUT_SECONDS` | Timeout per attempt | `10` | No |
| `RERANKER_MAX_RETRIES` | Retries (0–5) | `2` | No |
| `RERANKER_MAX_CANDIDATES` | Most chunks sent (1–100) | `50` | No |
| `RERANKER_MAX_DOCUMENT_CHARS` | Characters sent per chunk | `8000` | No |
| `RERANKER_MAX_TOTAL_CHARS` | Characters sent per request | `200000` | No |
| `CONTEXT_MAX_TOKENS` | Default and maximum context budget (100–32000) | `4000` | No |
| `CONTEXT_MAX_CHUNKS` | Most passages in a context (1–50) | `10` | No |
| `CONTEXT_TOKENIZER` | tiktoken encoding used for the budget | `cl100k_base` | No |
| `CONTEXT_ORDERING_STRATEGY` | `relevance` or `document` | `relevance` | No |
| `LLM_TIMEOUT_SECONDS` | Groq request timeout | `60` | No |
| `RAG_MAX_ANSWER_TOKENS` | Answer limit, including reasoning (256–32000) | `2048` | No |
| `CHAT_HISTORY_MAX_MESSAGES` | Recent messages used for follow-ups (0–50) | `6` | No |
| `CHAT_HISTORY_MAX_TOKENS` | Token budget for that history (100–8000) | `1500` | No |
| `AGENTIC_DEFAULT_STRATEGY` | Plan used when analysis fails: `hybrid` or `semantic` | `hybrid` | No |
| `AGENTIC_MAX_CANDIDATES` | Most candidates a plan retrieves (10–50) | `40` | No |
| `AGENTIC_DEFAULT_CONTEXT_TOKENS` | Planned context budget, capped by `CONTEXT_MAX_TOKENS` | `4000` | No |
| `QUERY_ANALYSIS_TIMEOUT_SECONDS` | Time allowed for analysis (up to 60) | `10` | No |
| `MAX_RETRIEVAL_RETRIES` | Extra retrieval attempts (0–2) | `1` | No |
| `EVALUATION_TIMEOUT_SECONDS` | Time allowed per evaluation (up to 60) | `20` | No |
| `MIN_RELEVANCE_SCORE` | Relevance needed to answer (0–1) | `0.6` | No |
| `MIN_COVERAGE_SCORE` | Coverage needed to answer (0–1) | `0.7` | No |
| `LANGFUSE_ENABLED` | Turn tracing on | `false` | No |
| `LANGFUSE_PUBLIC_KEY` | Project public key | none | When enabled |
| `LANGFUSE_SECRET_KEY` | Project secret key | none | When enabled |
| `LANGFUSE_BASE_URL` | Cloud region or your server | `https://cloud.langfuse.com` | No |
| `LANGFUSE_SAMPLE_RATE` | Share of requests traced (0–1) | `1.0` | No |
| `LANGFUSE_TIMEOUT_SECONDS` | Export timeout (1–60) | `5` | No |
| `STORAGE_DIR` | Upload directory | `<project>/storage/documents` | No |
| `MAX_UPLOAD_BYTES` | Upload size limit | `10485760` (10 MiB) | No |
| `MAX_PDF_PAGES` | PDF page limit | `500` | No |
| `MAX_EXTRACTED_CHARS` | Extracted text limit | `2000000` | No |
| `CHUNK_SIZE_TOKENS` | Chunk size (16–8000) | `800` | No |
| `CHUNK_OVERLAP_TOKENS` | Overlap, less than chunk size | `120` | No |

Tests also read `TEST_DATABASE_URL`. By default they use the database name from
`DATABASE_URL` with `_test` appended.

## API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/` | Welcome message |
| `GET` | `/api/v1/health` | Application health |
| `GET` | `/api/v1/health/database` | Database connectivity |
| `POST` | `/api/v1/documents/upload` | Upload a document |
| `GET` | `/api/v1/documents/` | List your documents |
| `GET` | `/api/v1/documents/{document_id}` | Document and processing status |
| `POST` | `/api/v1/documents/{document_id}/process` | Extract text |
| `GET` | `/api/v1/documents/{document_id}/text` | Extracted text |
| `POST` | `/api/v1/documents/{document_id}/chunk` | Create chunks |
| `GET` | `/api/v1/documents/{document_id}/chunks` | List chunks |
| `POST` | `/api/v1/documents/{document_id}/embed` | Embed chunks |
| `GET` | `/api/v1/documents/{document_id}/embeddings` | Embedding progress |
| `POST` | `/api/v1/search/semantic` | Search by meaning |
| `POST` | `/api/v1/search/hybrid` | Meaning and keywords |
| `POST` | `/api/v1/search/reranked` | Hybrid, then rerank |
| `POST` | `/api/v1/search/context` | Rerank, then build LLM context |
| `POST` | `/api/v1/rag/ask` | Grounded answer with citations |
| `POST` | `/api/v1/chat/sessions` | Create a conversation |
| `GET` | `/api/v1/chat/sessions` | List your conversations |
| `GET` | `/api/v1/chat/sessions/{session_id}` | Conversation with messages |
| `DELETE` | `/api/v1/chat/sessions/{session_id}` | Delete a conversation |
| `POST` | `/api/v1/chat/sessions/{session_id}/messages` | Send a message |
| `POST` | `/api/v1/rag/agentic/ask` | Analyse, plan, retrieve, answer |
| `POST` | `/api/v1/rag/agentic/evaluate` | Judge retrieved evidence without answering |
| `POST` | `/api/v1/llm/generate` | Send a prompt to the LLM |

### Health

```bash
curl http://127.0.0.1:8000/api/v1/health
```

```json
{"status": "healthy", "application": "ResearchIQ", "environment": "development"}
```

`/api/v1/health/database` returns `{"status": "healthy", "database": "connected"}`,
or `503`.

### Upload, list and retrieve

```bash
curl -F "file=@paper.pdf" http://127.0.0.1:8000/api/v1/documents/upload
curl http://127.0.0.1:8000/api/v1/documents/
curl http://127.0.0.1:8000/api/v1/documents/$ID
```

Upload returns `201`:

<!-- schema: UploadResponse -->
```json
{
  "message": "Document uploaded successfully.",
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "filename": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13.pdf",
  "status": "pending"
}
```

Retrieval returns one object like this; listing returns an array of them:

<!-- schema: DocumentRead -->
```json
{
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "title": "paper",
  "filename": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13.pdf",
  "status": "completed",
  "error_message": null,
  "created_at": "2027-01-01T10:00:00Z"
}
```

Errors: `400` unsupported, empty or mismatched file; `413` too large; `404` unknown
document.

### Process and read text

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/$ID/process
curl http://127.0.0.1:8000/api/v1/documents/$ID/text
```

Processing returns the document, with `status` `completed` or `failed` (and an
`error_message`). Scanned PDFs need OCR, which is not supported. Text response:

<!-- schema: DocumentText -->
```json
{
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "version": 1,
  "pages": [{"page": 1, "text": "..."}]
}
```

`409` means already processing or completed (`process`), or not processed (`text`).

### Chunks

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/$ID/chunk
curl "http://127.0.0.1:8000/api/v1/documents/$ID/chunks?limit=100&offset=0"
```

<!-- schema: ChunkResult -->
```json
{"document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13", "version": 1, "chunk_count": 12, "created": true}
```

Repeating the request returns `"created": false`. `limit` is 1–500. Listing returns:

<!-- schema: ChunkList -->
```json
{
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "version": 1,
  "document_version_id": "7c1a5e90-2b3f-4d8a-9e6c-0f4b2a8d1c37",
  "total": 12,
  "chunks": [
    {
      "id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "chunk_index": 0,
      "content": "...",
      "token_count": 800,
      "page_start": 1,
      "page_end": 2,
      "metadata": {"tokenizer": "cl100k_base"}
    }
  ]
}
```

### Embeddings

```bash
curl -X POST http://127.0.0.1:8000/api/v1/documents/$ID/embed
curl http://127.0.0.1:8000/api/v1/documents/$ID/embeddings
```

<!-- schema: EmbeddingRunResult -->
```json
{
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "provider": "gemini",
  "model": "gemini-embedding-2",
  "dimensions": 768,
  "created": 12,
  "skipped": 0,
  "failed": 0,
  "error": null
}
```

Progress is reported without returning vectors:

<!-- schema: EmbeddingStatus -->
```json
{
  "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
  "version": 1,
  "provider": "gemini",
  "model": "gemini-embedding-2",
  "dimensions": 768,
  "status": "completed",
  "total_chunks": 12,
  "embedded_chunks": 12,
  "pending_chunks": 0,
  "last_embedded_at": "2027-01-01T10:05:00Z"
}
```

Rerunning `embed` only sends chunks that have no embedding.

### Search

Semantic and hybrid search take `query` (1–2000 characters), `top_k` (1–50,
default 5) and an optional `document_id`. Reranked search also takes `candidate_k`
(up to 50, at least `top_k`; default 20, or `top_k` if larger).

```bash
curl -X POST http://127.0.0.1:8000/api/v1/search/semantic \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?", "top_k": 5}'
```

<!-- schema: SemanticSearchResponse -->
```json
{
  "query": "What are the main findings?",
  "results": [
    {
      "chunk_id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
      "document_name": "paper.pdf",
      "content": "...",
      "similarity": 0.71,
      "page_number": 3,
      "page_end": 4,
      "chunk_index": 2
    }
  ],
  "total": 1
}
```

Hybrid search (`/search/hybrid`) returns the same fields, with `rrf_score`,
`semantic_rank` and `keyword_rank` in place of `similarity`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/search/reranked \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge prevent prompt injection?", "top_k": 5, "candidate_k": 20}'
```

<!-- schema: RerankedSearchResponse -->
```json
{
  "query": "How does GuardForge prevent prompt injection?",
  "results": [
    {
      "chunk_id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
      "document_name": "research.pdf",
      "content": "...",
      "rrf_score": 0.032,
      "rerank_score": 0.94,
      "semantic_rank": 1,
      "keyword_rank": 1,
      "page_number": 2,
      "page_end": 3,
      "chunk_index": 1
    }
  ],
  "total": 1
}
```

### Context assembly

`/search/context` runs reranked search and packs the best passages into one block
of text, ready to be given to an LLM. **It does not generate an answer.**

```bash
curl -X POST http://127.0.0.1:8000/api/v1/search/context \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge protect documents?", "top_k": 5, "candidate_k": 20, "max_context_tokens": 4000}'
```

The fields are those of reranked search, plus `max_context_tokens` (100 up to
`CONTEXT_MAX_TOKENS`) and `ordering`. Here `top_k` is the most passages to include,
capped by `CONTEXT_MAX_CHUNKS`.

<!-- schema: AssembledContext -->
```json
{
  "query": "How does GuardForge protect documents?",
  "context": "[Source 1: research.pdf, pages 2-3]\n<passage>\nRelevant passage...\n</passage>",
  "sources": [
    {
      "source_id": 1,
      "chunk_id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
      "document_name": "research.pdf",
      "page_number": 2,
      "page_end": 3,
      "chunk_index": 1,
      "rerank_score": 0.94,
      "rrf_score": 0.032,
      "semantic_rank": 1,
      "keyword_rank": 1
    }
  ],
  "total_chunks": 1,
  "total_tokens": 26,
  "max_tokens": 4000,
  "ordering": "relevance",
  "omitted": {"duplicates": 0, "over_budget": 0}
}
```

- **Budget.** Models charge by tokens and have limited input, so the limit applies
  to the exact final text, including labels and delimiters. It is not the model's
  context window: leave room for instructions and the answer. `cl100k_base` is not
  the tokenizer of `gpt-oss-20b`, so treat the count as approximate for that model
  and keep a margin.
- **Selection.** Passages are taken best first and never cut. One that does not fit
  is skipped, and a smaller lower-ranked one may still be used.
- **Duplicates.** Repeated IDs, identical text and passages wholly contained in a
  selected passage of the same document are dropped. Overlapping neighbours stay.
- **Ordering.** `relevance` (default) puts the best passage first. `document`
  groups passages by document, best document first, in reading order.
- **Attribution.** Each `source_id` matches a `[Source N: ...]` label.
- **Untrusted text.** Passages are delimited, and look-alike markers inside them
  are altered (`<passage>` becomes `‹passage>`). This does not prevent prompt
  injection by itself; the answering prompt must treat passages as data only.

An empty `context` means nothing was found or nothing fitted the budget.

| Status | Meaning |
|---|---|
| `404` | Unknown document or conversation, or one you do not own |
| `422` | Invalid request |
| `502` | Embedding, reranking or LLM provider failed |
| `503` | Missing provider key, or database failure |
| `504` | Reranking or LLM provider timed out |

### Ask a question

Retrieves, reranks, assembles context and asks the LLM to answer from it. The request
fields and limits are those of `/search/context`.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/rag/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge protect documents?", "top_k": 5}'
```

<!-- schema: RAGResponse -->
```json
{
  "query": "How does GuardForge protect documents?",
  "answer": "GuardForge ... [Source 1].",
  "status": "answered",
  "citations": [
    {
      "source_id": 1,
      "chunk_id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
      "document_name": "research.pdf",
      "page_number": 2,
      "page_end": 3
    }
  ],
  "sources": [
    {
      "source_id": 1,
      "chunk_id": "b84d2f16-6c0a-4b9e-a3d7-5e1f8c2a4b90",
      "document_id": "3f2b8c1e-9a4d-4e6b-8f1a-2c5d7e9b0a13",
      "document_name": "research.pdf",
      "page_number": 2,
      "page_end": 3,
      "chunk_index": 1,
      "rerank_score": 0.94,
      "rrf_score": 0.032,
      "semantic_rank": 1,
      "keyword_rank": 1
    }
  ],
  "context_tokens": 420,
  "context_chunks": 1,
  "model": "openai/gpt-oss-20b",
  "truncated": false
}
```

| `status` | Meaning |
|---|---|
| `answered` | The answer cites at least one supplied source |
| `insufficient_context` | The model declined, cited nothing valid, or no passage fitted the budget |
| `no_results` | Retrieval found nothing; the LLM was not called |

`truncated` means the answer hit `RAG_MAX_ANSWER_TOKENS`.

**What grounding guarantees.** Citations can only refer to passages that were sent to
the model; other markers are removed, and an answer with no valid citation is
withheld. This does **not** prove that a cited passage supports the claim, or that
every sentence is supported. Check important answers against the sources.

**Prompt injection.** Passages are delimited and the system prompt tells the model
to treat them as data. This reduces the risk but cannot eliminate it. The endpoint
gives the model no tools, which limits what a successful injection can do.

Retrieved passages and the question are sent to Groq.

### Conversations

Apply the migration first: `uv run alembic upgrade head`.

```bash
BASE=http://127.0.0.1:8000/api/v1/chat/sessions
curl -X POST $BASE -H "Content-Type: application/json" -d '{}'          # returns "id"
curl -X POST $BASE/$ID/messages -H "Content-Type: application/json" \
  -d '{"query": "What is GuardForge?"}'
curl -X POST $BASE/$ID/messages -H "Content-Type: application/json" \
  -d '{"query": "How does it protect documents?"}'
curl "$BASE?limit=50&offset=0"
curl $BASE/$ID
curl -X DELETE $BASE/$ID                                                # 204
```

Creating a conversation (`201`) takes an optional `title`:

<!-- schema: ChatSessionRead -->
```json
{
  "id": "9d3e7a10-5b2c-4f81-a6d4-1c8e0b5f2a47",
  "title": "New conversation",
  "created_at": "2027-01-01T10:00:00Z",
  "updated_at": "2027-01-01T10:00:00Z"
}
```

Reading one returns the same fields plus `messages` in order:

<!-- schema: ChatSessionDetail -->
```json
{
  "id": "9d3e7a10-5b2c-4f81-a6d4-1c8e0b5f2a47",
  "title": "What is GuardForge?",
  "created_at": "2027-01-01T10:00:00Z",
  "updated_at": "2027-01-01T10:01:00Z",
  "messages": [
    {
      "id": "1a6f4c92-7d3b-4e05-b8c1-9f2a6d0e3b74",
      "role": "user",
      "content": "What is GuardForge?",
      "citations": null,
      "status": null,
      "created_at": "2027-01-01T10:01:00Z"
    }
  ]
}
```

Sending a message takes the same fields as `/rag/ask`. It returns `session_id`,
`user_message`, `assistant_message` and `rag` (the `/rag/ask` response, whose
`query` is the standalone question that was searched).

**How follow-ups work.** Recent messages are used only to rewrite the new message
into a standalone question. The existing RAG pipeline then answers that question
from your documents, so earlier answers are never used as evidence. Follow-ups cost
one extra LLM call. Requests that act on the previous answer itself, such as "make
that shorter", are not supported.

Both messages are saved together after generation succeeds; failures store nothing.
`409` means the conversation changed while answering, so send the message again.
Stored citations are a snapshot taken when the answer was written. History is sent
to Groq and stored unencrypted in PostgreSQL.

### Agentic question answering

One LLM call describes the question, then fixed rules choose how to retrieve. The
evidence is judged before answering, with at most one retry by default.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/rag/agentic/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge sign documents?"}'
```

`document_id` and `session_id` are optional. With a `session_id`, follow-ups are
understood from history and the turn is saved to that conversation.

The response contains the `/rag/ask` fields (`query` is your original question) plus:

<!-- fragment -->
```json
{
  "retrieval_query": "How does GuardForge sign documents?",
  "analysis": {
    "intent": "procedural",
    "complexity": "simple",
    "topics": ["document signing"],
    "entities": ["GuardForge"],
    "keywords": ["sign"],
    "semantic_useful": true,
    "exact_match_important": true,
    "multiple_requirements": false,
    "is_follow_up": false
  },
  "plan": {
    "strategy": "hybrid",
    "top_k": 4,
    "candidate_k": 15,
    "use_reranking": true,
    "max_context_tokens": 3000,
    "document_id": null
  },
  "executed": {"strategy": "hybrid", "reranked": true, "fallbacks": []},
  "session_id": null
}
```

| Question | Strategy | `top_k` / candidates | Rerank |
|---|---|---|---|
| Simple, conceptual | semantic | 4 / 15 | No |
| Depends on exact names, codes or phrases | hybrid | by complexity | Yes |
| Moderate | by wording | 6 / 25 | Yes |
| Complex, comparison or multi-part | by wording | 10 / 40 | Yes |

The planner contains no LLM, so a model cannot set limits, choose documents or
select an unknown strategy. Fallbacks are listed in `executed.fallbacks`:
`analysis_unavailable`, `invalid_plan`, `reranker_not_configured`,
`reranking_failed`. Cohere is optional here. When reranking or RRF did not run, the
matching score in `sources` is `null`.

### Evidence evaluation and self-correction

Before answering, Groq scores the passages for relevance and coverage and lists
what is missing. The server answers only if both scores reach their thresholds, the
model judges the evidence sufficient and it names at least one real source.

If not, and a retry could help, the search runs again with an improved query, wider
limits and, for semantic plans, hybrid retrieval. Useful passages from the first
attempt are kept, ownership and `document_id` never change, and every attempt is
judged against your question, not the rewritten query.

```bash
curl -X POST http://127.0.0.1:8000/api/v1/rag/agentic/evaluate \
  -H "Content-Type: application/json" \
  -d '{"query": "How does GuardForge rotate keys?"}'
```

This returns `verdict` (`sufficient`, `insufficient` or `no_results`) with sources
and no answer. It accepts `query` and an optional `document_id`. Both agentic
endpoints include:

<!-- fragment -->
```json
{
  "evaluation": {
    "relevance": 0.9,
    "coverage": 0.4,
    "sufficient": false,
    "missing_information": ["key rotation"],
    "supporting_source_ids": [1],
    "retry_likely_to_help": true,
    "improved_query": "GuardForge key rotation",
    "issues": ["low_coverage", "evaluator_insufficient"]
  },
  "initial_strategy": "hybrid",
  "final_strategy": "hybrid",
  "retry_performed": true,
  "retry_reason": "low_coverage",
  "retrieval_attempts": 2
}
```

`evaluation` describes the attempt whose passages are returned. It is `null` when
there was nothing to judge; an empty search is not retried. If the first evaluation
fails or is invalid, the request returns `502` and no answer. If only the retry
fails, the result is `insufficient_context` with `retry_failed` in
`executed.fallbacks`.

The scores are a model's judgement, not a measurement, and text in a document could
try to influence them. Citation checks still apply to the answer.

With default settings a request makes at most five LLM calls: follow-up rewrite,
analysis, two evaluations and one answer.

### LLM generation

```bash
curl -X POST http://127.0.0.1:8000/api/v1/llm/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain RAG in three sentences."}'
```

Returns `{"answer": "...", "model": "openai/gpt-oss-20b"}`, or `502` on any failure.
It does **not** search your documents.

## How retrieval works

| Stage | What it does | Strength |
|---|---|---|
| Semantic search | Compares the query embedding with chunk embeddings by cosine distance | Finds paraphrases |
| Keyword search | PostgreSQL full-text matching (`english` configuration, GIN index) | Finds names, identifiers, exact phrases |
| RRF | Merges the two rankings by position | No need to compare unlike scores |
| Reranking | A cross-encoder reads the query and each chunk together | More precise final ordering |

Keyword search is part of hybrid search; it has no endpoint of its own. A plain
question matches chunks containing any of its words, ranking fuller matches first.
Quotes, `-word` and `OR` are applied as written, but exclusions do not affect the
semantic side. Punctuation is not indexed (`C++` is searched as `c`).

**Example.** For "How does GuardForge prevent prompt injection?", semantic search
can find a passage about "filtering malicious instructions", keyword search finds
passages naming GuardForge, RRF favours chunks both methods found, and the reranker
moves the passage that actually answers the question to the top.

### Scores are not interchangeable

| Score | Meaning |
|---|---|
| `similarity` | `1 - cosine distance`, from -1 to 1 |
| `rrf_score` | Sum of `1 / (k + rank)`; at most about 0.0328 with two methods and `k = 60` |
| `rerank_score` | Cohere relevance, 0 to 1; useful for ordering, not a probability or percentage |

Reranking only reorders candidates that hybrid search found; it cannot recover a
passage that retrieval missed. Duplicate and blank chunks are skipped. If the
payload limits are reached, the lowest-ranked candidates are dropped. If Cohere
fails, the request fails; it does not silently return hybrid order.

Reranking sends the query and candidate chunk text to Cohere, and embedding sends
document text to Google. Check each provider's data-use terms before using private
documents. Free or trial keys have rate limits; see
[Cohere's limits](https://docs.cohere.com/docs/rate-limits).

## Database design

Conversations are stored in `chat_sessions` (owned by a user) and `chat_messages`
(ordered by `sequence`, with `citations` as JSONB). Deleting a session deletes its
messages.

```mermaid
erDiagram
    USERS ||--o{ DOCUMENTS : owns
    USERS ||--o{ CHAT_SESSIONS : has
    CHAT_SESSIONS ||--o{ CHAT_MESSAGES : contains
    DOCUMENTS ||--o{ DOCUMENT_VERSIONS : has
    DOCUMENT_VERSIONS ||--o{ DOCUMENT_CHUNKS : "split into"
    DOCUMENT_CHUNKS ||--o{ CHUNK_EMBEDDINGS : "embedded as"

    USERS {
        uuid id PK
        string email UK
        string full_name
    }
    DOCUMENTS {
        uuid id PK
        uuid owner_id FK
        string title
        string filename
        string status
        text error_message
    }
    DOCUMENT_VERSIONS {
        uuid id PK
        uuid document_id FK
        int version
        string file_hash
        jsonb pages
    }
    DOCUMENT_CHUNKS {
        uuid id PK
        uuid document_id FK
        uuid document_version_id FK
        int chunk_index
        text content
        tsvector content_tsv
        int token_count
        int page_start
        int page_end
        jsonb metadata
    }
    CHUNK_EMBEDDINGS {
        uuid id PK
        uuid chunk_id FK
        string provider
        string model
        int dimensions
        vector embedding
    }
```

- A composite foreign key stops a chunk pointing at another document's version.
- `content_tsv` is a generated column with a GIN index.
- Embeddings are `vector(768)` with an HNSW cosine index, one per chunk, provider
  and model. Search uses only the latest document version.
- HNSW filters after scanning, so searches enable pgvector's iterative scan.

## Observability

Tracing is off by default. When enabled, each pipeline request (`POST` under
`/rag`, `/search`, `/chat/.../messages`, `/llm`, and document `chunk`/`embed`)
becomes one [Langfuse](https://langfuse.com/docs) trace.

| Span | Main metadata |
|---|---|
| Request (root) | request ID, status, latency, failed stage, error type; for agentic requests also attempts, strategies, verdict, context size |
| `query_rewrite`, `query_analysis`, `retrieval_planning` | intent, complexity, plan limits, fallbacks |
| `retrieval.hybrid` / `semantic` / `keyword`, `embedding` | chunk counts, candidate limit, model |
| `reranking`, `context_assembly` | candidates, chunks, context tokens |
| `evidence_evaluation`, `self_correction_retry` | scores, issues, attempt, reason |
| `answer_generation`, `llm.completion` | status, citations, model, token usage |

**Privacy.** No questions, passages, answers, document names, user IDs, keys or
exception messages are recorded. As a result you cannot replay a prompt in
Langfuse. Response headers carry `X-Request-ID` (you may supply your own) and,
when tracing, `X-Trace-ID`.

**If Langfuse is unavailable**, requests continue normally; spans that cannot be
sent are dropped.

### Setup with Langfuse Cloud

Create a project at <https://cloud.langfuse.com>, copy its keys into `.env`, set
`LANGFUSE_ENABLED=true` (and `LANGFUSE_BASE_URL` for your region) and restart.

### Local setup

This needs a separate stack of seven containers; Langfuse recommends at least 4
cores, 16 GiB memory and 100 GiB disk for a VM. The Python SDK used here requires
server version 4.59.0 or later. Follow the
[official Docker Compose guide](https://langfuse.com/self-hosting/deployment/docker-compose)
in a directory **outside** this repository (it includes a script that generates
secrets):

```bash
git clone https://github.com/langfuse/langfuse.git && cd langfuse
# create .env with the guide's secrets script, then:
docker compose up -d
curl http://localhost:3000/api/public/health
```

Open <http://localhost:3000>, sign up, create a project and API keys, and set
`LANGFUSE_BASE_URL=http://localhost:3000`. Langfuse has its own PostgreSQL; do not
merge it with this project's Compose file.

### Verify

Send a request, then look up the returned trace ID in the Langfuse UI:

```bash
curl -i -X POST http://127.0.0.1:8000/api/v1/rag/agentic/ask \
  -H "Content-Type: application/json" -d '{"query": "What is in my documents?"}'
```

## Testing

Tests use a separate database and never call Gemini, Groq or Cohere.

```bash
docker compose up -d postgres
docker compose exec postgres createdb -U researchiq researchiq_test   # first time
uv run pytest -v
uv run ruff check src tests migrations
```

Database tests are skipped if the test database is unavailable, so check the
summary. Keep that database empty and do not run migrations against it: fixtures
create tables inside a transaction and roll them back. The suite covers extraction,
chunking, providers (with fake transports), APIs, ownership, transaction handling
and health.

## Development workflow

```bash
git checkout -b feature/short-name
# make changes
uv run ruff check src tests migrations
uv run pytest -v

# only when models change; review the generated file before applying it
uv run alembic revision --autogenerate -m "describe the change"
uv run alembic upgrade head

git add <files>
git commit -m "Describe the change"
git push -u origin feature/short-name
```

## Security

Implemented:

- Keys are read from environment variables; `.env` is ignored by Git.
- Document and search queries filter by owner.
- Uploads have an extension allowlist, signature checks, size, page and text limits,
  and server-generated file names.
- Database access goes through SQLAlchemy with bound parameters.
- Search provider errors are returned without response bodies or credentials.

**Not implemented, and required before exposing this service:**

- **Authentication.** Every request acts as one development user.
- `/api/v1/llm/generate` has no access control or prompt size limit, so anyone who
  can reach it can spend your Groq quota.
- Rate limiting and malware scanning.
- `docker-compose.yml` publishes port 5432 on all interfaces with a development
  password. Bind it to `127.0.0.1` and change the password.

## Roadmap

**Completed**

- [x] Upload and text extraction
- [x] Token-based chunking
- [x] Gemini embeddings with pgvector
- [x] Semantic and hybrid search with RRF
- [x] Cross-encoder reranking
- [x] Token-budgeted context assembly
- [x] Grounded answers with source citations
- [x] Persistent conversations
- [x] Query analysis and retrieval planning

**Planned**

- [ ] Advanced query rewriting and decomposition
- [x] Evidence evaluation with a bounded retry
- [ ] Graph-based agent workflows
- [ ] Retrieval and answer evaluation
- [x] Tracing with Langfuse
- [ ] Metrics, dashboards and alerting
- [ ] Authentication and production deployment

### Further improvements

Background processing for large documents, document deletion and re-indexing, OCR
for scanned PDFs, structure-aware chunking, and continuous integration.

## License

No license has been added yet, so no permission to reuse the code is granted.

## Author

**Adarsh Singh** · <https://github.com/IdealAdarsh9>
